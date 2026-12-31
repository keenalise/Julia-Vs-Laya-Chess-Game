#!/usr/bin/env python3
"""Stage 11 GUI: watch Laya play Julia in a browser.

    python pipeline/serve_match.py --port 8420

Serves one page on 127.0.0.1 and runs the match in a background thread. The page
polls for state; no websockets, no external assets, no CDN. The board is rendered
by python-chess as SVG, so there are no piece images to manage.

The engine rule from match.py holds here too: Stockfish annotates the log and marks
mistakes, and is never passed to a player. Full games are saved to matches/gui-*.json
so learn_from_games.py can learn from them.
"""
import argparse, json, os, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess, chess.svg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from player import Player, add_play_args, final_result, finished, make_book, play_kwargs

SF = os.path.expanduser("~/tools/stockfish/stockfish/stockfish-linux-x86-64-universal")

HISTORY_FILE = "matches/gui_history.json"

STATE = {"status": "idle", "moves": [], "score": {"Laya": 0.0, "Julia": 0.0},
         "games": [], "history": [], "totals": {"Laya": 0.0, "Julia": 0.0, "games": 0},
         "fen": chess.STARTING_FEN, "svg": "", "thinking": None, "turn": "white",
         "game_no": 0, "total_games": 0, "white": "", "black": "",
         "result": "", "termination": "", "error": None}


def load_history():
    """Past games survive a restart; the running tally is cumulative."""
    try:
        h = json.load(open(HISTORY_FILE))
    except Exception:
        h = []
    tot = {"Laya": 0.0, "Julia": 0.0, "games": len(h)}
    for g in h:
        if g["result"] == "1-0":
            tot[g["white"]] += 1
        elif g["result"] == "0-1":
            tot[g["black"]] += 1
        else:
            tot[g["white"]] += 0.5
            tot[g["black"]] += 0.5
    STATE["history"] = h[-200:]
    STATE["totals"] = tot


def append_history(rec):
    try:
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        h = []
        try:
            h = json.load(open(HISTORY_FILE))
        except Exception:
            pass
        h.append(rec)
        json.dump(h, open(HISTORY_FILE, "w"), indent=1)
    except Exception:
        pass
    load_history()
LOCK = threading.Lock()
ARGS = None
BOOK = None
PLAYERS = {}


def render(board, lastmove=None, check=None):
    return chess.svg.board(board, lastmove=lastmove, check=check, size=440,
                           coordinates=True)


def set_state(**kw):
    with LOCK:
        STATE.update(kw)


def run_match(a):
    try:
        engine = None
        if not a.no_eval:
            import chess.engine
            engine = chess.engine.SimpleEngine.popen_uci(SF)
            engine.configure({"Threads": 1, "Hash": 128})

        book = [None]
        if a.start_fens and os.path.exists(a.start_fens):
            book = []
            for line in open(a.start_fens):
                line = line.strip()
                if line:
                    book.append(json.loads(line)["fen"] if line.startswith("{") else line)

        laya, julia = PLAYERS["Laya"], PLAYERS["Julia"]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        saved = []
        for i in range(1, a.games + 1):
            w, b = (laya, julia) if i % 2 == 1 else (julia, laya)
            fen = book[((i - 1) // 2) % len(book)]
            board = chess.Board(fen) if fen else chess.Board()
            start_ply = len(board.move_stack)
            history, moves, full = [], [], []
            set_state(status="playing", game_no=i, total_games=a.games,
                      white=w.name, black=b.name, moves=[], result="",
                      termination="", fen=board.fen(), svg=render(board),
                      thinking=None)
            reason = None
            while True:
                reason = finished(board)
                if reason:
                    break
                if len(board.move_stack) - start_ply >= a.max_plies:
                    reason = "max_plies"; break
                p = w if board.turn == chess.WHITE else b

                def on_round(name, rnd, opts, scores, pick, ms, final=False):
                    order = sorted(range(len(opts)), key=lambda k: -scores[k])
                    set_state(thinking=dict(
                        model=name, round=rnd + 1, final=final, pick=pick,
                        ms=round(ms, 1),
                        top=[dict(san=opts[k], score=round(scores[k], 3))
                             for k in order[:8]]))
                    time.sleep(a.round_delay)

                t0 = time.perf_counter()
                mv, info = p.decide(board, history, f"{stamp}-{i}", on_round)
                dt = time.perf_counter() - t0
                if len(info.get("equal", [])) == 1:     # search found one clear best
                    set_state(thinking=dict(
                        model=p.name, round=1, final=True, pick=info["equal"][0],
                        ms=round(dt * 1000, 1),
                        top=[dict(san=info["equal"][0], score=info["search_cp"])]))
                if mv is None:
                    reason = "no_legal_moves"; break
                if mv not in board.legal_moves:
                    reason = f"illegal:{p.name}"; break

                san = board.san(mv)
                rec = dict(ply=len(board.move_stack) - start_ply + 1, mover=p.name,
                           color="white" if board.turn == chess.WHITE else "black",
                           san=san, seconds=round(dt, 3),
                           legal=board.legal_moves.count(),
                           depth=info.get("search_depth"))
                game_rec = dict(ply=len(board.move_stack), mover=p.name, san=san,
                                uci=mv.uci(), fen_before=board.fen(),
                                legal_count=rec["legal"],
                                history=" ".join(history[-24:]), **info)
                if engine is not None:                      # OBSERVER ONLY
                    try:
                        an = engine.analyse(board, chess.engine.Limit(depth=a.eval_depth))
                        bc = an["score"].pov(board.turn).score(mate_score=10000)
                        bm = board.san(an["pv"][0]) if an.get("pv") else None
                        board.push(mv)
                        af = engine.analyse(board, chess.engine.Limit(depth=a.eval_depth))
                        ac = af["score"].pov(not board.turn).score(mate_score=10000)
                        board.pop()
                        rec.update(sf_best=bm, cp=ac,
                                   cp_loss=None if None in (bc, ac) else max(0, bc - ac))
                        game_rec.update(sf_best_cp=bc, sf_played_cp=ac,
                                        cp_loss=rec["cp_loss"])
                        if BOOK is not None:
                            BOOK.record(p.name, board, mv, bc, ac)
                    except chess.engine.EngineError as e:
                        print(f"Stockfish error, move not annotated: {e}", flush=True)
                full.append(game_rec)
                history.append(san)
                board.push(mv)
                moves.append(rec)
                set_state(fen=board.fen(), moves=list(moves),
                          turn="white" if board.turn == chess.WHITE else "black",
                          svg=render(board, lastmove=mv,
                                     check=board.king(board.turn) if board.is_check() else None))
                time.sleep(a.move_delay)

            result = final_result(board, reason)
            saved.append(dict(game_no=i, white=w.name, black=b.name, result=result,
                              termination=reason, plies=len(full),
                              start_fen=fen or chess.STARTING_FEN, moves=full))
            with open(f"matches/gui-{stamp}.json", "w") as f:
                json.dump(dict(games=saved), f)
            if BOOK is not None:
                BOOK.save()
            with LOCK:
                if result == "1-0":
                    STATE["score"][w.name] += 1
                elif result == "0-1":
                    STATE["score"][b.name] += 1
                else:
                    STATE["score"][w.name] += 0.5
                    STATE["score"][b.name] += 0.5
                STATE["games"].append(dict(n=i, white=w.name, black=b.name,
                                           result=result, termination=reason,
                                           plies=len(board.move_stack) - start_ply))
            append_history(dict(
                ts=time.strftime("%Y-%m-%d %H:%M"), white=w.name, black=b.name,
                result=result, termination=reason or "normal",
                plies=len(board.move_stack) - start_ply,
                start=("book" if fen else "standard")))
            with LOCK:
                STATE["history"] = STATE["history"]
            set_state(result=result, termination=reason or "normal", thinking=None)
            time.sleep(1.0)

        if engine:
            engine.quit()
        set_state(status="done", thinking=None)
    except Exception:
        set_state(status="error", error=traceback.format_exc()[-1500:], thinking=None)


PAGE = """<!doctype html><meta charset=utf-8><title>Laya vs Julia</title>
<style>
:root{--bg:#f6f7f9;--fg:#15181d;--mut:#6b7280;--card:#fff;--line:#e5e7eb;--accent:#2563eb}
@media(prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e8eaed;--mut:#9aa1ab;--card:#171a20;--line:#272b33}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:18px;display:grid;
grid-template-columns:460px 1fr;gap:18px}
@media(max-width:900px){.wrap{grid-template-columns:1fr}}
h1{font-size:18px;margin:0 0 2px}.sub{color:var(--mut);font-size:12px;margin-bottom:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:14px}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px}
.who{font-weight:600}.badge{font-size:11px;color:var(--mut);border:1px solid var(--line);
border-radius:99px;padding:1px 8px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:3px 6px;text-align:left;border-bottom:1px solid var(--line);font-size:12.5px}
th{color:var(--mut);font-weight:500}
.mv{max-height:260px;overflow:auto}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden}
.bar>i{display:block;height:100%;background:var(--accent)}
.sc{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
button{font:inherit;padding:7px 14px;border-radius:8px;border:1px solid var(--line);
background:var(--accent);color:#fff;cursor:pointer}button:disabled{opacity:.5;cursor:default}
.err{white-space:pre-wrap;font:11px ui-monospace,monospace;color:#b91c1c}
.note{font-size:11.5px;color:var(--mut)}
.sides{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
.side{border:1px solid var(--line);border-radius:8px;padding:9px 11px}
.side.act{border-color:var(--accent);box-shadow:0 0 0 2px color-mix(in srgb,var(--accent) 22%,transparent)}
.pc{display:flex;align-items:center;gap:7px}
.chip{width:13px;height:13px;border-radius:3px;border:1px solid var(--line);display:inline-block}
.nm{font-weight:650;font-size:16px;margin-top:3px}
.turn{margin-left:auto;color:var(--accent);opacity:0;font-size:11px}
.turn.on{opacity:1}
.win{color:#16a34a}.loss{color:#dc2626}.draw{color:var(--mut)}
</style>
<div class=wrap>
 <div>
  <h1>Laya vs Julia</h1>
  <div class=sub>Fine-tuned System One decision models · python-chess arbitrates ·
    Stockfish observes only</div>
  <div class=sub id=setup style="margin-top:-8px"></div>
  <div class=card><div id=board></div></div>
 </div>
 <div>
  <div class=card>
   <div class=row><div><div class=who id=hdr>idle</div>
     <div class=note id=meta></div></div>
    <button id=go onclick=start()>Start match</button></div>

   <div class=sides>
     <div class=side id=sideW>
       <div class=pc><span class=chip style="background:#f4f4f5;color:#111"></span>
         <span class=note>White</span><span class=turn id=turnW>&#9679;</span></div>
       <div class=nm id=nmW>&mdash;</div></div>
     <div class=side id=sideB>
       <div class=pc><span class=chip style="background:#1f2430;color:#fff"></span>
         <span class=note>Black</span><span class=turn id=turnB>&#9679;</span></div>
       <div class=nm id=nmB>&mdash;</div></div>
   </div>

   <div class=row style="margin-top:12px">
     <div><div class=note>Laya &mdash; this session</div><div class=sc id=sl>0</div></div>
     <div><div class=note>Julia &mdash; this session</div><div class=sc id=sj>0</div></div>
     <div style="flex:1;text-align:right"><div class=note id=alltime></div></div></div>
  </div>
  <div class=card><div class=note style="margin-bottom:6px">Thinking</div>
    <div id=think class=note>—</div></div>
  <div class=card><div class=note style="margin-bottom:6px">Moves</div>
    <div class=mv><table id=mv></table></div></div>
  <div class=card><div class=note style="margin-bottom:6px">Previous games
    <span id=histn></span></div>
    <div class=mv><table id=hist></table></div></div>
  <div class=card id=errc style=display:none><div class=err id=err></div></div>
 </div>
</div>
<script>
// Every DOM write goes through set()/html(): a missing element must never be able
// to abort the update loop. An earlier version wrote to a removed node directly,
// which threw and silently froze the board, move list and thinking panel.
function set(id,t){const e=document.getElementById(id); if(e) e.textContent=t;}
function html(id,t){const e=document.getElementById(id); if(e) e.innerHTML=t;}
function esc(s){return (s+'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}

async function start(){
  const b=document.getElementById('go'); if(b) b.disabled=true;
  await fetch('api/start',{method:'POST'});
}

async function tick(){
  let s; try{ s = await (await fetch('api/state')).json(); }catch(e){ return; }
  try{
    html('board', s.svg||'');
    set('setup', s.setup||'');
    set('sl', s.score.Laya);
    set('sj', s.score.Julia);
    set('hdr', s.status==='idle' ? 'Ready'
              : (s.white ? s.white+' (White) vs '+s.black+' (Black)' : '-'));
    set('meta', (s.total_games? 'game '+s.game_no+' of '+s.total_games : '')
              + (s.result? ' \u00b7 '+s.result+' ('+s.termination+')' : '')
              + (s.status==='done'? ' \u00b7 match complete' : ''));

    set('nmW', s.white||'-');
    set('nmB', s.black||'-');
    const playing = s.status==='playing';
    const wOn = playing && s.turn==='white', bOn = playing && s.turn==='black';
    const el=id=>document.getElementById(id);
    if(el('turnW')) el('turnW').className = 'turn'+(wOn?' on':'');
    if(el('turnB')) el('turnB').className = 'turn'+(bOn?' on':'');
    if(el('sideW')) el('sideW').className = 'side'+(wOn?' act':'');
    if(el('sideB')) el('sideB').className = 'side'+(bOn?' act':'');

    const t2 = s.totals || {games:0, Laya:0, Julia:0};
    html('alltime', 'all time \u00b7 '+t2.games+' games<br>Laya '+t2.Laya+' \u2014 Julia '+t2.Julia);

    const t = s.thinking;
    if(!t){ html('think','-'); }
    else {
      const bars = t.top.map(o=>{
        const w = Math.max(2, Math.min(100, (o.score+6)*9));
        return '<tr><td style=width:58px>'+esc(o.san)+'</td>'
             + '<td style=width:52px>'+o.score.toFixed(2)+'</td>'
             + '<td><div class=bar><i style=width:'+w+'%></i></div></td></tr>';
      }).join('');
      html('think', '<b>'+esc(t.model)+'</b> round '+t.round+(t.final?' (final)':'')
                  + ' \u00b7 '+t.ms+' ms \u00b7 picks <b>'+esc(t.pick)+'</b>'
                  + '<table>'+bars+'</table>');
    }

    const mv = (s.moves||[]).slice().reverse().slice(0,40).map(m=>
      '<tr><td style=width:34px>'+m.ply+'</td>'
     +'<td style=width:62px>'+esc(m.mover)+'</td>'
     +'<td style=width:62px><b>'+esc(m.san)+'</b></td>'
     +'<td style=width:52px>'+(m.cp_loss==null?'':m.cp_loss+'cp')+'</td>'
     +'<td>'+(m.sf_best?'SF: '+esc(m.sf_best):'')+'</td></tr>').join('');
    html('mv', '<tr><th>#</th><th>model</th><th>move</th><th>loss</th><th>engine</th></tr>'+mv);

    const hs = (s.history||[]).slice().reverse().slice(0,60);
    set('histn', '('+(s.totals? s.totals.games : 0)+' stored)');
    html('hist', '<tr><th>when</th><th>White</th><th>Black</th><th>result</th>'
               + '<th>plies</th><th>end</th></tr>'
               + hs.map(g=>'<tr><td style=width:92px>'+esc(g.ts||'')+'</td>'
                 +'<td>'+esc(g.white)+'</td><td>'+esc(g.black)+'</td>'
                 +'<td class='+(g.result==='1/2-1/2'?'draw':'win')+'>'+esc(g.result)+'</td>'
                 +'<td style=width:42px>'+g.plies+'</td>'
                 +'<td>'+esc(g.termination||'')+'</td></tr>').join(''));

    if(s.error){
      const c=el('errc'); if(c) c.style.display='';
      set('err', s.error);
    }
    const b=el('go'); if(b) b.disabled = (s.status==='playing');
  }catch(e){ console.error('tick failed', e); }
}
setInterval(tick,400); tick();
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0].lstrip("/")
        if path in ("", "index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path == "api/state":
            with LOCK:
                body = json.dumps(STATE).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path.lstrip("/") == "api/start":
            with LOCK:
                busy = STATE["status"] == "playing"
            if not busy:
                set_state(status="playing", error=None, games=[],
                          score={"Laya": 0.0, "Julia": 0.0})
                threading.Thread(target=run_match, args=(ARGS,), daemon=True).start()
            self._send(200, b'{"ok":true}', "application/json")
        else:
            self._send(404, b"not found", "text/plain")


def main():
    global ARGS, BOOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--laya", default="runs/laya-conv/model")
    ap.add_argument("--julia", default="runs/julia-chess-poc/model")
    ap.add_argument("--laya-meta", default="data/dataset_meta.json")
    ap.add_argument("--julia-meta", default="data/julia/dataset_meta.json")
    ap.add_argument("--device", default="cuda")
    add_play_args(ap)
    ap.add_argument("--start-fens", default=None,
                    help="optional opening book; default is the standard start position")
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--eval-depth", type=int, default=8)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--move-delay", type=float, default=0.45,
                    help="pause after each move so a human can follow it")
    ap.add_argument("--round-delay", type=float, default=0.12,
                    help="pause after each knockout round, to show the scoring")
    ARGS = ap.parse_args()

    os.makedirs("matches", exist_ok=True)
    BOOK = make_book(ARGS)
    print("loading models (first load takes a few seconds)...", flush=True)
    PLAYERS["Laya"] = Player("Laya", ARGS.laya, ARGS.laya_meta, ARGS.device,
                             **play_kwargs(ARGS, "laya", BOOK))
    PLAYERS["Julia"] = Player("Julia", ARGS.julia, ARGS.julia_meta, ARGS.device,
                              **play_kwargs(ARGS, "julia", BOOK))
    for p in PLAYERS.values():
        print(f"  {p.name}: G={p.g} representation={p.representation} "
              f"history={p.use_history} search_depth={p.search_depth}")
    def label(which):
        d = PLAYERS[which.capitalize()].search_depth
        ck = os.path.basename(os.path.dirname(getattr(ARGS, which)))
        return f"{which.capitalize()}: {ck}" + (f" + search d{d}" if d else " (model only)")
    STATE["setup"] = (f"{label('laya')}   ·   {label('julia')}   ·   "
                      + (f"{BOOK.size()} known mistakes avoided" if BOOK else "mistake book off"))
    load_history()
    print(f"  loaded {STATE['totals']['games']} past games from {HISTORY_FILE}")
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    print(f"\n  open  http://127.0.0.1:{ARGS.port}\n", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
