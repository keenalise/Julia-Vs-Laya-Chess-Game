#!/usr/bin/env python3
"""Stage 11: the Laya vs Julia match environment (research doc §13).

    python pipeline/match.py --games 2

python-chess is the sole arbiter: it generates the legal moves, validates every
push, and decides termination. A model can only ever return a move from the list
python-chess handed it, so an illegal move is structurally impossible.

STOCKFISH IS AN OBSERVER. It is created here, used only to annotate positions
for the log and to mark mistakes, and is never passed to a player. Pass --no-eval to
run with no engine at all, or --no-mistake-book so its marks do not affect play.

Per move it records: the FEN before, the move in SAN and UCI, every knockout
round with all option scores, latency, and Stockfish's eval and best move.
Per game it writes a PGN plus a JSON record.
"""
import argparse, datetime, json, os, sys, time
import chess, chess.pgn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from player import Player, add_play_args, final_result, finished, make_book, play_kwargs

SF = os.path.expanduser(
    "~/tools/stockfish/stockfish/stockfish-linux-x86-64-universal")


def choose_move(player, board, history_san, log, salt=""):
    """Player.decide(), with every model round written to `log`."""
    def on_round(name, rnd, opts, scores, pick, ms, final=False):
        log.append(dict(round=rnd, final=final, options=opts,
                        scores=[round(s, 4) for s in scores], pick=pick,
                        ms=round(ms, 2)))
    return player.decide(board, history_san, salt, on_round)


def play_game(white, black, engine, args, game_no, start_fen=None):
    board = chess.Board(start_fen) if start_fen else chess.Board()
    history_san, moves_rec = [], []
    reason = None
    start_ply = len(board.move_stack)

    while True:
        reason = finished(board)
        if reason:
            break
        if board.fullmove_number > args.max_moves:
            reason = "max_moves"; break
        if len(board.move_stack) - start_ply >= args.max_plies:
            reason = "max_plies"; break

        player = white if board.turn == chess.WHITE else black
        fen_before = board.fen()
        rounds = []
        t0 = time.perf_counter()
        try:
            mv, info = choose_move(player, board, history_san, rounds,
                                   salt=f"{args.salt}-{game_no}")
        except Exception as e:                    # invalid model output / crash
            reason = f"model_error:{player.name}:{type(e).__name__}"; break
        elapsed = time.perf_counter() - t0

        if mv is None:
            reason = "no_legal_moves"; break
        if mv not in board.legal_moves:           # cannot happen; assert anyway
            reason = f"illegal_move:{player.name}:{mv.uci()}"; break
        if args.move_timeout and elapsed > args.move_timeout:
            reason = f"timeout:{player.name}:{elapsed:.1f}s"; break

        san = board.san(mv)
        rec = dict(ply=len(board.move_stack), mover=player.name,
                   color="white" if board.turn == chess.WHITE else "black",
                   fen_before=fen_before, san=san, uci=mv.uci(),
                   legal_count=board.legal_moves.count(),
                   history=" ".join(history_san[-24:]),
                   decisions=len(rounds), seconds=round(elapsed, 4), rounds=rounds,
                   **info)
        if engine is not None:                    # OBSERVER ONLY
            try:
                info = engine.analyse(board, chess.engine.Limit(depth=args.eval_depth))
                best = info["pv"][0] if info.get("pv") else None
                best_cp = info["score"].pov(board.turn).score(mate_score=10000)
                board.push(mv)
                after = engine.analyse(board, chess.engine.Limit(depth=args.eval_depth))
                after_cp = after["score"].pov(not board.turn).score(mate_score=10000)
                board.pop()
                rec.update(sf_best=board.san(best) if best else None,
                           sf_best_cp=best_cp, sf_played_cp=after_cp,
                           cp_loss=None if (best_cp is None or after_cp is None)
                                   else max(0, best_cp - after_cp))
                if player.book is not None:
                    player.book.record(player.name, board, mv, best_cp, after_cp)
            except chess.engine.EngineError as e:
                print(f"    Stockfish error, move not annotated: {e}")
        history_san.append(san)
        board.push(mv)
        moves_rec.append(rec)

    result = final_result(board, reason)          # a ply cap counts as a draw (§13.3)

    game = chess.pgn.Game()
    game.headers.update({
        "Event": "Laya vs Julia (Stage 11)", "Site": "local",
        "Date": datetime.date.today().strftime("%Y.%m.%d"),
        "Round": str(game_no), "White": white.name, "Black": black.name,
        "Result": result, "Termination": reason or "normal",
        "WhiteType": "program", "BlackType": "program",
    })
    if start_fen:
        game.headers["FEN"] = start_fen
        game.headers["SetUp"] = "1"
        game.setup(chess.Board(start_fen))
    node = game
    replay = chess.Board(start_fen) if start_fen else chess.Board()
    for mv in [m for m in board.move_stack][start_ply:] if start_fen else board.move_stack:
        node = node.add_variation(mv)
    game.headers["PlyCount"] = str(len(board.move_stack) - start_ply)

    return dict(game_no=game_no, white=white.name, black=black.name,
                result=result, termination=reason or "normal",
                plies=len(board.move_stack) - start_ply,
                start_fen=start_fen or chess.STARTING_FEN, final_fen=board.fen(),
                moves=moves_rec, pgn=str(game))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--laya", default="runs/laya-conv/model")
    ap.add_argument("--julia", default="runs/julia-chess-poc/model")
    ap.add_argument("--laya-meta", default="data/dataset_meta.json")
    ap.add_argument("--julia-meta", default="data/julia/dataset_meta.json")
    ap.add_argument("--device", default="cuda")
    add_play_args(ap)
    ap.add_argument("--out", default="matches")
    ap.add_argument("--max-moves", type=int, default=200)
    ap.add_argument("--max-plies", type=int, default=240)
    ap.add_argument("--move-timeout", type=float, default=60.0)
    ap.add_argument("--eval-depth", type=int, default=10)
    ap.add_argument("--no-eval", action="store_true",
                    help="run with no Stockfish process at all")
    ap.add_argument("--start-fens", default=None,
                    help="file of held-out start positions (one FEN or JSON row per "
                         "line). Each is played TWICE with colours swapped. Without "
                         "this every game starts from the standard position.")
    ap.add_argument("--salt", default=None,
                    help="seed for the variation between games; default = new each "
                         "run. Reuse a printed value to repeat a run")
    ap.add_argument("--swap-colors", action="store_true", default=True,
                    help="alternate colours between games (fair matches, §14.3)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    a.salt = a.salt or time.strftime("%Y%m%d%H%M%S")
    book = make_book(a)
    print(f"salt {a.salt}" + (f", mistake book: {book.size()} moves" if book else
                              ", mistake book off"))
    print(f"loading Laya  from {a.laya}")
    laya = Player("Laya", a.laya, a.laya_meta, a.device,
                  **play_kwargs(a, "laya", book))
    print(f"  G={laya.g} representation={laya.representation} "
          f"history={laya.use_history} search_depth={laya.search_depth}")
    print(f"loading Julia from {a.julia}")
    julia = Player("Julia", a.julia, a.julia_meta, a.device,
                   **play_kwargs(a, "julia", book))
    print(f"  G={julia.g} representation={julia.representation} "
          f"history={julia.use_history} search_depth={julia.search_depth}")

    engine = None
    if not a.no_eval:
        import chess.engine
        engine = chess.engine.SimpleEngine.popen_uci(SF)
        engine.configure({"Threads": 1, "Hash": 128})
        print(f"Stockfish attached as OBSERVER only (depth {a.eval_depth})")

    start_fens = [None]
    if a.start_fens:
        start_fens = []
        for line in open(a.start_fens):
            line = line.strip()
            if not line:
                continue
            start_fens.append(json.loads(line)["fen"] if line.startswith("{") else line)
        print(f"opening book: {len(start_fens)} held-out start positions, "
              f"each played twice with colours swapped")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    pgn_path = os.path.join(a.out, f"laya-vs-julia-{stamp}.pgn")
    json_path = os.path.join(a.out, f"laya-vs-julia-{stamp}.json")
    games, score = [], {"Laya": 0.0, "Julia": 0.0}

    for i in range(1, a.games + 1):
        # §13 requirement: Laya is White in game 1; colours swap thereafter so the
        # comparison is not confounded by the first-move advantage (§14.3).
        w, b = (laya, julia) if (not a.swap_colors or i % 2 == 1) else (julia, laya)
        # Colour-swapped PAIRS share a start position, so the pair is a matched
        # comparison of the two models on the same chess (§14.3).
        fen = start_fens[((i - 1) // 2) % len(start_fens)]
        print(f"\n--- game {i}/{a.games}: {w.name} (White) vs {b.name} (Black)"
              + (f"  [book {((i-1)//2) % len(start_fens) + 1}]" if a.start_fens else ""),
              flush=True)
        t0 = time.time()
        g = play_game(w, b, engine, a, i, start_fen=fen)
        dt = time.time() - t0
        if g["result"] == "1-0":
            score[w.name] += 1
        elif g["result"] == "0-1":
            score[b.name] += 1
        else:
            score[w.name] += 0.5; score[b.name] += 0.5
        cps = [min(1000, m["cp_loss"]) for m in g["moves"] if m.get("cp_loss") is not None]
        print(f"    {g['result']}  ({g['termination']}, {g['plies']} plies, {dt:.0f}s)"
              + (f"  mean CPL {sum(cps)/len(cps):.0f}, blunders "
                 f"{100*sum(c >= 300 for c in cps)/len(cps):.1f}%" if cps else ""))
        games.append(g)
        with open(pgn_path, "a") as f:
            f.write(g["pgn"] + "\n\n")
        with open(json_path, "w") as f:
            json.dump(dict(games=games, score=score), f, indent=1)
        if book:
            book.save()

    if engine:
        engine.quit()

    if book:
        print(f"\nmistake book now holds {book.size()} moves ({book.path})")
    print(f"\n=== RESULT after {a.games} games")
    for name in ("Laya", "Julia"):
        print(f"  {name:6s} {score[name]:5.1f} / {a.games}")
    for p in (laya, julia):
        if p.calls:
            print(f"  {p.name:6s} {p.calls} decisions, {p.total_ms/p.calls:.1f} ms each")
    print(f"  PGN  {pgn_path}\n  JSON {json_path}")


if __name__ == "__main__":
    main()
