import io, json, sys, time, random, chess, chess.pgn, chess.engine, torch
from julia.model import JuliaDecisionModel
from julia.data import Collator
from transformers import AutoTokenizer

SF="/home/keen-alise/tools/stockfish/stockfish/stockfish-linux-x86-64-universal"
MODELS={"JULIA":"/home/keen-alise/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0",
        "LAYA":"/home/keen-alise/.cache/systemone/models/convai-innovations--laya/snapshots/2026.09.25"}
N=int(sys.argv[1]) if len(sys.argv)>1 else 40
DEPTH=12; TOPK=12
random.seed(7)

# 1) collect positions from real games
txt=open('sample2gb.pgn',errors='ignore').read(4_000_000)
pgn=io.StringIO(txt); pos=[]
while len(pos)<N*4:
    g=chess.pgn.read_game(pgn)
    if g is None: break
    try: we=int(g.headers.get("WhiteElo",0))
    except: continue
    if we<1800: continue
    b=g.board(); mv_list=list(g.mainline_moves())
    for i,mv in enumerate(mv_list):
        if 8<=i<=70 and b.legal_moves.count()>=5:
            pos.append((b.fen(), mv.uci()))
        b.push(mv)
random.shuffle(pos); pos=pos[:N]
print(f"positions sampled: {len(pos)}", flush=True)

# 2) Stockfish ground truth: multipv candidates + evals
eng=chess.engine.SimpleEngine.popen_uci(SF)
eng.configure({"Threads":4,"Hash":256})
data=[]
t0=time.time()
for fen,human in pos:
    b=chess.Board(fen)
    info=eng.analyse(b, chess.engine.Limit(depth=DEPTH), multipv=min(TOPK,b.legal_moves.count()))
    cands=[]
    for e in info:
        mv=e["pv"][0]
        sc=e["score"].pov(b.turn)
        cp=sc.score(mate_score=10000)
        cands.append((mv.uci(), cp))
    data.append(dict(fen=fen, human=human, cands=cands, best=cands[0][0], best_cp=cands[0][1]))
eng.quit()
print(f"stockfish depth{DEPTH} multipv done in {time.time()-t0:.0f}s", flush=True)
json.dump(data, open('probe_positions.json','w'))

# 3) each model scores the candidate list
def run(name, path):
    tok=AutoTokenizer.from_pretrained(path+"/tokenizer")
    maxlen=512 if name=="LAYA" else 1024
    m=JuliaDecisionModel.from_pretrained(path).eval()
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    m=m.to(dev)
    coll=Collator(tok, maxlen, 192)
    agree=0; cploss=[]; legal=0; tms=[]
    for d in data:
        b=chess.Board(d["fen"])
        opts=[c[0] for c in d["cands"]]
        cpmap={c[0]:c[1] for c in d["cands"]}
        side="White" if b.turn else "Black"
        row=dict(state=f"FEN: {d['fen']}\nSide to move: {side}",
                 question=f"Which move is best for {side}?",
                 type="choice", options=opts)
        t=time.time()
        with torch.inference_mode():
            batch={k:v.to(dev) for k,v in coll([row], include_targets=False).items()}
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev=='cuda'):
                lg=m(**batch)
        tms.append((time.time()-t)*1000)
        pick=opts[int(lg[0,:len(opts)].argmax())]
        if chess.Move.from_uci(pick) in b.legal_moves: legal+=1
        if pick==d["best"]: agree+=1
        cploss.append(max(0, d["best_cp"]-cpmap[pick]))
    del m; torch.cuda.empty_cache()
    n=len(data)
    print(f"\n=== {name} (base, no fine-tuning) on {n} positions, candidates from SF depth{DEPTH} top{TOPK}")
    print(f"  legal-move rate        : {100*legal/n:.1f}%   (guaranteed by construction: picks from legal list)")
    print(f"  top-1 == SF best move  : {100*agree/n:.1f}%   (random baseline ~{100/ (sum(len(d['cands']) for d in data)/n):.1f}%)")
    print(f"  mean centipawn loss    : {sum(cploss)/n:.1f} cp")
    print(f"  median centipawn loss  : {sorted(cploss)[n//2]:.1f} cp")
    print(f"  blunders (>=300cp loss): {100*sum(1 for x in cploss if x>=300)/n:.1f}%")
    print(f"  mean latency           : {sum(tms)/len(tms):.1f} ms/decision on {dev}")
    return dict(agree=agree/n, cpl=sum(cploss)/n)

res={k:run(k,v) for k,v in MODELS.items()}
# human-move agreement reference
hb=sum(1 for d in data if d["human"]==d["best"])/len(data)
print(f"\nReference: human (>=1800 Elo) move == SF best in {100*hb:.1f}% of these positions")
json.dump(res, open('probe_results.json','w'))
