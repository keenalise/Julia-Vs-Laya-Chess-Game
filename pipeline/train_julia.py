#!/usr/bin/env python3
"""Stage 6: Julia chess proof-of-concept fine-tune (Pipeline B, research doc §11).

INDEPENDENT of Pipeline A by construction: its own process, its own tokeniser,
its own run directory, its own optimiser. The ONLY thing shared with Laya is the
loss function (Studio's `proper` scoring rule) and the immutable splits, both
deliberately, so the two results are comparable.

Two things force this script to differ from train_laya.py -- neither is taste:

1. Julia ships no `rl_agent_config.json`, so Studio's `load_training_model`
   cannot build it. The model comes from `JuliaDecisionModel.from_pretrained`
   instead, and `TE.decision_logits` is adapted (Julia's forward takes no
   `detach_encoder` and returns a bare tensor, not a tuple) so that
   `TE.batch_loss` -- the identical objective Laya trains under -- still drives
   training unchanged.

2. Training all 144.3M parameters OOMs on this 4 GB card (measured: 3.42 GB
   peak before failing at batch 8). The token embedding is frozen, which is
   justified independently of memory: it holds 98.3M parameters, 68% of the
   model, for a 256,000-token multilingual vocabulary that chess rows barely
   touch. Result: 46.0M trainable, 2.93 GB peak. The whole transformer stack
   and head still train.

Per §11.2 Julia also gets G=20, representation B (SAN + rule facts) and move
history -- all three measured to fit its 512-token option budget and rejected
by Laya's 192-token one.
"""
import argparse, json, os, random, sys, time
import torch

STUDIO = os.path.expanduser("~/.local/share/systemone/studio/app")
JULIA = os.path.expanduser(
    "~/.cache/systemone/models/supersonic-labs--julia-1/snapshots/1.0.0")
sys.path[:0] = [STUDIO, JULIA, os.path.dirname(os.path.abspath(__file__))]

from layastudio import torch_engine as TE
from layastudio.engine import HYPERPARAMETERS
from julia.data import sequence
from julia.model import JuliaDecisionModel
from transformers import AutoTokenizer

JULIA_DIR = JULIA


def julia_logits(model, batch, *, encoder_frozen=False):
    """Studio's decision_logits expects (logits, actions) and a detach_encoder
    kwarg; Julia's forward provides neither. Adapting here lets TE.batch_loss --
    the same `proper` objective Laya trains under -- drive this model unchanged."""
    return model(batch["input_ids"], batch["attention_mask"], batch["marker_pos"],
                 batch["marker_mask"], batch["qtype"]).float()


TE.decision_logits = julia_logits


DATA_DIR = "data"


def load_rows(split):
    return [json.loads(l) for l in open(os.path.join(DATA_DIR, f"{split}.jsonl"))]


def shuffled(row, rng):
    """Reshuffle this row's options, carrying target/teacher_logits/cp with them.

    §10: the model scores one marker per option POSITION, so if the best move
    sat at a fixed index the model would learn the index. Studio reshuffles
    every epoch; this does the same for per-row options.
    """
    n = len(row["options"])
    order = list(range(n))
    rng.shuffle(order)
    tl = [row["teacher_logits"][i] for i in order]
    cp = [row["meta"]["cp"][i] for i in order]
    return dict(options=[row["options"][i] for i in order],
                teacher_logits=tl, cp=cp,
                target=max(range(n), key=lambda i: cp[i]),
                state=row["state"], question=row["question"], type=row["type"])


def encode(tok, r, max_len, head_len):
    probe = dict(state=r["state"], question=r["question"], type=r["type"],
                 options=r["options"])
    enc = sequence(tok, probe, max_len, head_len)
    soft = torch.tensor(r["teacher_logits"]).softmax(-1).tolist()
    return dict(ids=enc["ids"], markers=enc["markers"], qtype=enc["qtype"],
                target=soft, cp=r["cp"], hard=r["target"])


@torch.inference_mode()
def chess_eval(model, items, pad_id, device, batch_size=8):
    """Top-1 agreement with Stockfish's best move, and centipawn loss."""
    model.eval()
    agree = n = 0
    cpl, blunder, allpicks = [], 0, []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        batch = TE.collate(chunk, pad_id, device)
        logits = TE.decision_logits(model, batch)
        logits = logits.masked_fill(~batch["marker_mask"], -1e4)
        picks = logits.argmax(-1).tolist()
        for it, p in zip(chunk, picks):
            cps = it["cp"]
            p = min(p, len(cps) - 1)
            allpicks.append(p)
            loss = max(cps) - cps[p]
            cpl.append(loss)
            blunder += loss >= 300
            agree += (p == it["hard"])
            n += 1
    cpl.sort()
    # Headline top-1 is not comparable across pipelines: G=10 and G=20 produce
    # different option-count distributions, so chance itself differs. Report the
    # random baseline, and a >=5-option subset that both pipelines share.
    rnd = sum(1 / len(it["cp"]) for it in items) / n
    sub = [(p == it["hard"]) for it, p in zip(items, allpicks) if len(it["cp"]) >= 5]
    return dict(n=n, top1=agree / n,
                mean_cpl=sum(cpl) / n, median_cpl=cpl[n // 2],
                blunder_rate=blunder / n,
                random_baseline=rnd, lift_over_chance=agree / n - rnd,
                n_ge5=len(sub), top1_ge5=(sum(sub) / len(sub)) if sub else None,
                mean_options=sum(len(it["cp"]) for it in items) / n)


def fmt(tag, m):
    g5 = f"{m['top1_ge5']:6.1%}" if m.get('top1_ge5') is not None else "   n/a"
    return (f"  {tag:22s} top1={m['top1']:6.1%}  (chance={m['random_baseline']:5.1%}, "
            f"lift={m['lift_over_chance']:+5.1%})  top1>=5opt={g5}  "
            f"mean_cpl={m['mean_cpl']:7.1f}  median_cpl={m['median_cpl']:6.1f}  "
            f"blunder={m['blunder_rate']:6.1%}  (n={m['n']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5, help="§11.2: ~10x lower than LoRA")
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--head-len", type=int, default=512)
    ap.add_argument("--train-embedding", action="store_true",
                    help="also train the 98.3M token embedding (OOMs at batch 8)")
    ap.add_argument("--objective", default="proper", choices=["proper", "ce", "rlcd"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="runs/julia-chess-poc")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rows-per-epoch", type=int, default=0,
                    help="train.jsonl holds a different block of this many rows per epoch")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--base", default=None,
                    help="checkpoint to continue from (default: the stock model)")
    a = ap.parse_args()
    global DATA_DIR, JULIA_DIR
    DATA_DIR = a.data_dir
    if a.base:
        JULIA_DIR = a.base
        print(f"continuing from {JULIA_DIR}")

    hp = {**HYPERPARAMETERS, "method": "full", "objective": a.objective,
          "epochs": a.epochs, "batch_size": a.batch_size, "grad_accum": a.grad_accum,
          "lr": a.lr, "head_lr": a.head_lr, "precision": "float32",
          "seed": a.seed}

    random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(JULIA_DIR + "/tokenizer")

    train_rows, val_rows, test_rows = (load_rows(s) for s in ("train", "val", "test"))
    if a.limit:
        train_rows = train_rows[: a.limit]
    print(f"rows: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

    epoch_rows = [train_rows] * a.epochs
    if a.rows_per_epoch:
        epoch_rows = [train_rows[i * a.rows_per_epoch:(i + 1) * a.rows_per_epoch]
                      for i in range(a.epochs)]
        if any(len(r) != a.rows_per_epoch for r in epoch_rows):
            sys.exit("train.jsonl is too short for --epochs x --rows-per-epoch")

    TE.reset_peak(torch, device)
    model = JuliaDecisionModel.from_pretrained(JULIA_DIR).to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    if not a.train_embedding:
        model.encoder.embeddings.tok_embeddings.weight.requires_grad_(False)
    max_len, head_len = a.max_len, a.head_len
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    emb_state = "trained" if a.train_embedding else "FROZEN (98.3M, 68% of model)"
    print(f"JULIA full fine-tune, token embedding {emb_state}")
    print(f"  trainable {trainable/1e6:.1f}M / {total/1e6:.1f}M "
          f"({100*trainable/total:.1f}%)")
    print(f"context max_len={max_len} option budget={head_len}  device={device}")
    model.head_checkpointing = True

    fixed = lambda rows: [encode(tok, shuffled(r, random.Random(a.seed)), max_len, head_len)
                          for r in rows]
    val_items, test_items = fixed(val_rows), fixed(test_rows)
    # Length-sorted evaluation keeps block shapes uniform, which matters on a 4 GB
    # card: mixed-shape eval batches fragmented the heap enough to OOM the first
    # training step even though training alone fits.
    val_items.sort(key=lambda it: len(it["ids"]))
    test_items.sort(key=lambda it: len(it["ids"]))

    # ---- baseline on the SAME test rows, before any training
    base = chess_eval(model, test_items, tok.pad_token_id, device)
    torch.cuda.empty_cache()
    print(f"\n=== STARTING POINT {a.base or 'stock Julia'}, matched test rows")
    print(fmt("base", base))

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    enc_p = [p for n, p in named if n.startswith("encoder.")]
    head_p = [p for n, p in named if not n.startswith("encoder.")]
    groups = [{"params": head_p, "lr": hp["head_lr"]}]
    if enc_p:
        groups.insert(0, {"params": enc_p, "lr": hp["lr"]})
    opt = TE.mlx_adamw()(groups, lr=hp["head_lr"], weight_decay=hp["weight_decay"])
    per_epoch = (len(epoch_rows[0]) + a.batch_size - 1) // a.batch_size
    updates = (per_epoch + a.grad_accum - 1) // a.grad_accum * a.epochs
    warm = max(1, int(hp["warmup"] * updates))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, TE.schedule_factor(warm, updates))
    print(f"\ntraining {a.epochs} epochs, {updates} updates, warmup {warm}")

    @torch.inference_mode()
    def val_loss():
        model.eval(); tot = 0.0; k = 0
        for i in range(0, len(val_items), 8):
            b = TE.collate(val_items[i:i + 8], tok.pad_token_id, device)
            _, ce = TE.batch_loss(model, b, hp, 0.0, training=False)
            tot += ce.item() * len(val_items[i:i + 8]); k += len(val_items[i:i + 8])
        torch.cuda.empty_cache()
        return tot / k

    best = {"loss": val_loss(), "epoch": 0,
            "state": {n: p.detach().to('cpu', copy=True) for n, p in named}}
    print(f"  epoch 0  val_ce={best['loss']:.4f}")

    t_start = time.time()
    seen = 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        # reshuffle options every epoch (§10)
        items = [encode(tok, shuffled(r, rng), max_len, head_len) for r in epoch_rows[epoch - 1]]
        rng.shuffle(items)
        sigma = 0.4 + (0.1 - 0.4) * ((epoch - 1) / max(1, a.epochs - 1))
        t0 = time.time(); run = 0.0; nb = 0
        opt.zero_grad(set_to_none=True)
        for bi in range(0, len(items), a.batch_size):
            chunk = items[bi:bi + a.batch_size]
            batch = TE.collate(chunk, tok.pad_token_id, device)
            loss, ce = TE.batch_loss(model, batch, hp, sigma, training=True)
            (loss / a.grad_accum).backward()
            run += ce.item(); nb += 1; seen += len(chunk)
            del loss, ce, batch
            if nb % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for _, p in named], hp["max_grad_norm"])
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if nb % 100 == 0:
                el = time.time() - t0
                print(f"    e{epoch} {bi+len(chunk)}/{len(items)} "
                      f"ce={run/nb:.4f} {(bi+len(chunk))/el:.1f} rows/s "
                      f"vram={TE.peak_memory_gb(torch, device):.2f}GB", flush=True)
        vl = val_loss()
        print(f"  epoch {epoch}  train_ce={run/max(nb,1):.4f}  val_ce={vl:.4f}  "
              f"{len(items)/(time.time()-t0):.1f} rows/s  "
              f"peak={TE.peak_memory_gb(torch, device):.2f}GB")
        if vl < best["loss"]:
            best = {"loss": vl, "epoch": epoch,
                    "state": {n: p.detach().to('cpu', copy=True) for n, p in named}}
        elif not a.rows_per_epoch and epoch - best["epoch"] >= hp["patience"]:
            print(f"  early stop (patience {hp['patience']})"); break

    train_secs = time.time() - t_start
    with torch.no_grad():
        for n, p in named:
            p.copy_(best["state"][n].to(p.device))
    print(f"\nrestored best epoch {best['epoch']} (val_ce={best['loss']:.4f})")

    ft = chess_eval(model, test_items, tok.pad_token_id, device)
    print("\n=== RESULT on matched test rows")
    print(fmt("base", base))
    print(fmt("fine-tuned", ft))
    d = ft["top1"] - base["top1"]
    print(f"\n  top-1 change        : {base['top1']:.1%} -> {ft['top1']:.1%}  ({d:+.1%})")
    print(f"  mean CPL change     : {base['mean_cpl']:.0f} -> {ft['mean_cpl']:.0f} cp")
    print(f"  blunder rate change : {base['blunder_rate']:.1%} -> {ft['blunder_rate']:.1%}")
    print(f"\n  wall-clock training : {train_secs/60:.1f} min for {seen} rows "
          f"({seen/max(train_secs,1):.1f} rows/s)")
    print(f"  peak VRAM           : {TE.peak_memory_gb(torch, device):.2f} GB / 3.95 GB")

    os.makedirs(a.out, exist_ok=True)
    # Julia ships its own serializer; no LoRA to fuse, the whole stack is trained.
    ckpt = os.path.join(a.out, "model")
    try:
        model.save_pretrained(ckpt)
        import shutil
        shutil.copytree(JULIA_DIR + "/tokenizer", os.path.join(ckpt, "tokenizer"),
                        dirs_exist_ok=True)
        json.dump(dict(task="chess-move-ranking", stage="6-poc",
                       base="supersonic-labs/julia-1", hyperparameters=hp,
                       data=dict(dir=DATA_DIR, n_train=len(train_rows)),
                       base_metrics=base, finetuned_metrics=ft,
                       best_epoch=best["epoch"]),
                  open(os.path.join(ckpt, "julia_finetune.json"), "w"), indent=2)
        print(f"  checkpoint          : {ckpt}")
    except Exception as e:
        print(f"  CHECKPOINT SAVE FAILED: {type(e).__name__}: {e}")

    json.dump(dict(model="julia", hp=hp, checkpoint=ckpt, base=base, finetuned=ft,
                   best_epoch=best["epoch"], best_val_ce=best["loss"],
                   train_seconds=train_secs, rows_seen=seen,
                   rows_per_sec=seen / max(train_secs, 1),
                   peak_vram_gb=TE.peak_memory_gb(torch, device),
                   trainable=trainable, total=total,
                   n_train=len(train_rows), n_val=len(val_rows), n_test=len(test_rows)),
              open(os.path.join(a.out, "result.json"), "w"), indent=2)
    print(f"  wrote {a.out}/result.json")


if __name__ == "__main__":
    main()
