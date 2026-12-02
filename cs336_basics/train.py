"""Train a Transformer LM.

Example (TinyStories, low-resource CPU config):
  uv run python -m cs336_basics.train --train data/ts_train.npy --valid data/ts_valid.npy \
      --vocab-size 10000 --batch-size 32 --steps 5000 --lr 1e-3 --run-name ts_base

Logs one JSON object per line to runs/<run-name>/log.jsonl with step, wall-clock time, lr,
train loss, and (periodically) validation loss, so learning curves can be plotted against
both gradient steps and wall-clock time. Optionally mirrors to Weights & Biases (--wandb).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.data import get_batch, load_checkpoint, save_checkpoint
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import clip_gradients, cross_entropy
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--train", required=True, help="uint16 .npy of training token ids")
    p.add_argument("--valid", required=True, help="uint16 .npy of validation token ids")
    # model
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--norm", choices=["pre", "post", "none"], default="pre")
    p.add_argument("--ffn", choices=["swiglu", "silu"], default="swiglu")
    p.add_argument("--no-rope", action="store_true")
    p.add_argument("--tie-embeddings", action="store_true")
    # optimization
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=None, help="warmup iters (default: 5%% of steps)")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # infra
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32", help="autocast dtype")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--run-dir", default="runs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None, help="checkpoint path to resume from")
    p.add_argument("--max-minutes", type=float, default=None, help="stop early after this wall-clock budget")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="cs336-a1")
    p.add_argument("--diverge-loss", type=float, default=20.0, help="abort if train loss exceeds this / is NaN")
    return p.parse_args(argv)


@torch.no_grad()
def evaluate(model, data, args, rng) -> float:
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(data, args.batch_size, args.context_length, args.device, rng)
        with torch.autocast(args.device.split(":")[0], dtype=torch.bfloat16, enabled=args.dtype == "bfloat16"):
            logits = model(x)
        losses.append(cross_entropy(logits, y).item())
    model.train()
    return float(np.mean(losses))


def main(argv=None):
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    eval_rng_seed = args.seed + 12345

    run_name = args.run_name or time.strftime("run-%Y%m%d-%H%M%S")
    run_dir = Path(args.run_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    train_data = np.load(args.train, mmap_mode="r")
    valid_data = np.load(args.valid, mmap_mode="r")
    assert int(train_data[: 1 << 20].max()) < args.vocab_size, "token ids exceed vocab size"

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        norm=args.norm,
        ffn=args.ffn,
        use_rope=not args.no_rope,
        tie_embeddings=args.tie_embeddings,
        device=args.device,
    )
    print(f"params: {model.num_params():,} total, {model.num_params(non_embedding=True):,} non-embedding")

    # No weight decay on norm gains (1-D params).
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
    )

    start_step = 0
    if args.resume:
        start_step = load_checkpoint(args.resume, model, opt)
        print(f"resumed from {args.resume} at step {start_step}")

    train_model = torch.compile(model) if args.compile else model

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=run_name, config=vars(args))

    warmup = args.warmup if args.warmup is not None else max(1, int(0.05 * args.steps))
    min_lr = args.lr * args.min_lr_ratio
    log_f = open(run_dir / "log.jsonl", "a")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if wandb_run is not None:
            wandb_run.log(rec, step=rec["step"])

    t0 = time.time()
    tokens_per_step = args.batch_size * args.context_length
    diverged = False
    step = start_step
    for step in range(start_step, args.steps):
        lr = get_lr_cosine_schedule(step, args.lr, min_lr, warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr

        if step % args.eval_every == 0 and step > start_step:
            vl = evaluate(train_model, valid_data, args, np.random.default_rng(eval_rng_seed))
            elapsed = time.time() - t0
            print(f"step {step:6d} | valid loss {vl:.4f} | ppl {math.exp(vl):.2f} | {elapsed / 60:.1f} min", flush=True)
            log({"step": step, "time": elapsed, "valid_loss": vl, "tokens": step * tokens_per_step})

        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device, rng)
        with torch.autocast(args.device.split(":")[0], dtype=torch.bfloat16, enabled=args.dtype == "bfloat16"):
            logits = train_model(x)
        loss = cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = clip_gradients(model.parameters(), args.grad_clip) if args.grad_clip > 0 else torch.tensor(0.0)
        opt.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            lv = loss.item()
            elapsed = time.time() - t0
            print(f"step {step:6d} | loss {lv:.4f} | lr {lr:.2e} | gnorm {float(gnorm):.2f} | {elapsed:.0f}s", flush=True)
            log({"step": step, "time": elapsed, "train_loss": lv, "lr": lr, "grad_norm": float(gnorm)})
            if not math.isfinite(lv) or lv > args.diverge_loss:
                print("DIVERGED", flush=True)
                log({"step": step, "time": elapsed, "diverged": True})
                diverged = True
                break

        if args.ckpt_every and (step + 1) % args.ckpt_every == 0:
            save_checkpoint(model, opt, step + 1, run_dir / "ckpt.pt", config=vars(args))

        if args.max_minutes is not None and (time.time() - t0) / 60 > args.max_minutes:
            print("time budget exhausted", flush=True)
            break

    final_step = step + 1
    if not diverged:
        save_checkpoint(model, opt, final_step, run_dir / "ckpt.pt", config=vars(args))
        # A larger final evaluation for the reported number.
        args.eval_batches = max(args.eval_batches, 100)
        vl = evaluate(train_model, valid_data, args, np.random.default_rng(eval_rng_seed))
        elapsed = time.time() - t0
        print(f"FINAL step {final_step} | valid loss {vl:.4f} | ppl {math.exp(vl):.2f} | {elapsed / 60:.1f} min")
        log({"step": final_step, "time": elapsed, "valid_loss": vl, "final": True, "tokens": final_step * tokens_per_step})
    log_f.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
