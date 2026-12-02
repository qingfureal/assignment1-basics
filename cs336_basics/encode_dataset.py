"""Encode a text corpus into a uint16 .npy token array, in parallel.

The file is split into chunks at <|endoftext|> boundaries (the same chunking used for BPE
pre-tokenization), each chunk is encoded independently, and results are concatenated in order.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from cs336_basics.bpe import find_chunk_boundaries
from cs336_basics.tokenizer import Tokenizer

_TOK: Tokenizer | None = None


def _init(vocab, merges):
    global _TOK
    _TOK = Tokenizer.from_files(vocab, merges, special_tokens=["<|endoftext|>"])


def _encode(args):
    path, start, end = args
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
    return np.asarray(_TOK.encode(text), dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--merges", required=True)
    ap.add_argument("--num-processes", type=int, default=min(os.cpu_count() or 1, 96))
    args = ap.parse_args()

    size = os.path.getsize(args.input)
    with open(args.input, "rb") as f:
        bounds = find_chunk_boundaries(f, max(args.num_processes * 8, size // (16 << 20)), b"<|endoftext|>")
    tasks = [(args.input, s, e) for s, e in zip(bounds[:-1], bounds[1:])]
    t0 = time.time()
    with mp.get_context("fork").Pool(args.num_processes, initializer=_init, initargs=(args.vocab, args.merges)) as pool:
        parts = pool.map(_encode, tasks, chunksize=1)
    ids = np.concatenate(parts)
    np.save(args.output, ids)
    dt = time.time() - t0
    print(f"{args.input}: {size / 1e6:.1f} MB -> {len(ids):,} tokens ({size / len(ids):.2f} bytes/token) in {dt:.1f}s")


if __name__ == "__main__":
    main()
