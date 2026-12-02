"""Sampling from a trained TransformerLM with temperature and top-p (nucleus) sampling."""

from __future__ import annotations

import argparse

import torch

from cs336_basics.model import TransformerLM, softmax
from cs336_basics.tokenizer import Tokenizer


@torch.no_grad()
def generate(
    model: TransformerLM,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    model.eval()
    device = next(model.parameters()).device
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    out: list[int] = []
    for _ in range(max_new_tokens):
        ctx = ids[-model.context_length :]
        logits = model(ctx[None])[0, -1].float()
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            probs = softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_p, sorted_idx = probs.sort(descending=True)
                cum = sorted_p.cumsum(-1)
                # Keep the smallest prefix whose mass reaches top_p (always keep the top token).
                keep = (cum - sorted_p) < top_p
                sorted_p = sorted_p * keep
                probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_p)
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1, generator=generator))
        out.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
        ids = torch.cat((ids, torch.tensor([nxt], device=device)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--merges", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-samples", type=int, default=1)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    model = TransformerLM(
        vocab_size=c["vocab_size"],
        context_length=c["context_length"],
        d_model=c["d_model"],
        num_layers=c["num_layers"],
        num_heads=c["num_heads"],
        d_ff=c["d_ff"],
        rope_theta=c["rope_theta"],
        norm=c["norm"],
        ffn=c["ffn"],
        use_rope=not c["no_rope"],
        tie_embeddings=c.get("tie_embeddings", False),
    )
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.from_files(args.vocab, args.merges, special_tokens=["<|endoftext|>"])
    eos = tok.token_to_id[b"<|endoftext|>"]
    g = torch.Generator().manual_seed(args.seed)
    for i in range(args.num_samples):
        out = generate(model, tok.encode(args.prompt), args.max_new_tokens, args.temperature, args.top_p, eos, g)
        print(f"--- sample {i} ({len(out)} tokens) ---")
        print(args.prompt + tok.decode(out))


if __name__ == "__main__":
    main()
