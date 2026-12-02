"""Byte-level BPE tokenizer training.

Pipeline:
  1. Pre-tokenize the corpus (in parallel, split on document boundaries) with the GPT-2 regex,
     counting how often each pre-token occurs. Special tokens are hard boundaries and are
     never counted.
  2. Run the BPE merge loop over the *unique* pre-tokens weighted by their counts. Pair counts
     are maintained incrementally: after merging (A, B) only words that contained (A, B) are
     revisited. The most frequent pair is found with a lazy max-heap (stale entries are skipped).
"""

from __future__ import annotations

import heapq
import json
import multiprocessing as mp
import os
from collections import Counter, defaultdict
from typing import BinaryIO

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_PAT_RE = re.compile(PAT)


# --------------------------------------------------------------------------------------
# Pre-tokenization
# --------------------------------------------------------------------------------------


def find_chunk_boundaries(file: BinaryIO, desired_num_chunks: int, split_special_token: bytes) -> list[int]:
    """Chunk a file into pieces whose boundaries fall at the start of `split_special_token`."""
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    chunk_size = max(1, file_size // desired_num_chunks)
    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size
    mini = 4096
    for bi in range(1, len(boundaries) - 1):
        pos = boundaries[bi]
        file.seek(pos)
        while True:
            buf = file.read(mini)
            if buf == b"":
                boundaries[bi] = file_size
                break
            found = buf.find(split_special_token)
            if found != -1:
                boundaries[bi] = pos + found
                break
            pos += mini
    return sorted(set(boundaries))


def _special_split_re(special_tokens: list[str]):
    if not special_tokens:
        return None
    # Longest first so overlapping specials prefer the longer match.
    toks = sorted(special_tokens, key=len, reverse=True)
    return re.compile("|".join(re.escape(t) for t in toks))


def pretokenize_counts(text: str, special_tokens: list[str]) -> Counter[bytes]:
    """Count pre-tokens (as UTF-8 bytes) in `text`, treating special tokens as hard boundaries."""
    counts: Counter[str] = Counter()
    split_re = _special_split_re(special_tokens)
    segments = split_re.split(text) if split_re is not None else [text]
    for seg in segments:
        if seg:
            counts.update(m.group() for m in _PAT_RE.finditer(seg))
    return Counter({k.encode("utf-8"): v for k, v in counts.items()})


def _count_chunk(args: tuple[str, int, int, list[str]]) -> Counter[bytes]:
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    return pretokenize_counts(chunk, special_tokens)


def count_pretokens_file(
    input_path: str | os.PathLike, special_tokens: list[str], num_processes: int | None = None
) -> Counter[bytes]:
    input_path = str(input_path)
    file_size = os.path.getsize(input_path)
    if num_processes is None:
        # Small inputs are faster serially (process startup dominates).
        num_processes = 1 if file_size < (8 << 20) else min(os.cpu_count() or 1, 64)

    split_tok = (special_tokens[0] if special_tokens else "\n").encode("utf-8")
    if num_processes <= 1:
        with open(input_path, "rb") as f:
            text = f.read().decode("utf-8", errors="ignore")
        return pretokenize_counts(text, special_tokens)

    # Many more chunks than processes keeps memory per task small and balances load.
    desired = max(num_processes * 8, file_size // (64 << 20))
    with open(input_path, "rb") as f:
        bounds = find_chunk_boundaries(f, desired, split_tok)
    tasks = [(input_path, s, e, special_tokens) for s, e in zip(bounds[:-1], bounds[1:])]
    total: Counter[bytes] = Counter()
    with mp.get_context("fork").Pool(num_processes) as pool:
        for c in pool.imap_unordered(_count_chunk, tasks, chunksize=1):
            total.update(c)
    return total


# --------------------------------------------------------------------------------------
# Merge loop
# --------------------------------------------------------------------------------------


class _Desc:
    """Wraps a value so that heapq (a min-heap) pops the lexicographically *greatest* first."""

    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other: _Desc) -> bool:
        return self.v > other.v

    def __eq__(self, other) -> bool:
        return self.v == other.v


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int | None = None,
    pretoken_counts: Counter[bytes] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    special_tokens = list(special_tokens or [])

    # Vocabulary: special tokens first, then the 256 single bytes.
    vocab: dict[int, bytes] = {}
    for tok in special_tokens:
        b = tok.encode("utf-8")
        if b not in vocab.values():
            vocab[len(vocab)] = b
    byte_offset = len(vocab)
    for i in range(256):
        vocab[byte_offset + i] = bytes([i])

    num_merges = max(0, vocab_size - len(vocab))
    if pretoken_counts is None:
        pretoken_counts = count_pretokens_file(input_path, special_tokens, num_processes)

    # Each unique pre-token becomes a mutable list of token ids, weighted by frequency.
    words: list[list[int]] = []
    freqs: list[int] = []
    for tok_bytes, c in pretoken_counts.items():
        if len(tok_bytes) >= 2:
            words.append([byte_offset + b for b in tok_bytes])
            freqs.append(c)

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            pair_words[p].add(wi)

    def heap_key(p: tuple[int, int], c: int):
        return (-c, _Desc((vocab[p[0]], vocab[p[1]])), p)

    heap = [heap_key(p, c) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[bytes, bytes]] = []
    for _ in range(num_merges):
        best = None
        while heap:
            neg_c, _, p = heapq.heappop(heap)
            if pair_counts.get(p, 0) == -neg_c and -neg_c > 0:
                best = p
                break
        if best is None:
            break

        a, b = best
        new_id = len(vocab)
        vocab[new_id] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b]))

        changed: set[tuple[int, int]] = set()
        for wi in pair_words.pop(best, ()):
            w = words[wi]
            f = freqs[wi]
            # Rewrite the word with the merge applied.
            nw: list[int] = []
            i, n = 0, len(w)
            merged_any = False
            while i < n:
                if i + 1 < n and w[i] == a and w[i + 1] == b:
                    nw.append(new_id)
                    i += 2
                    merged_any = True
                else:
                    nw.append(w[i])
                    i += 1
            if not merged_any:
                continue
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
                changed.add(p)
            for p in zip(nw, nw[1:]):
                pair_counts[p] += f
                pair_words[p].add(wi)
                changed.add(p)
            words[wi] = nw

        pair_counts.pop(best, None)
        changed.discard(best)
        for p in changed:
            c = pair_counts[p]
            if c > 0:
                heapq.heappush(heap, heap_key(p, c))
            else:
                del pair_counts[p]
                pair_words.pop(p, None)

    return vocab, merges


# --------------------------------------------------------------------------------------
# Serialization (GPT-2 style printable-unicode JSON vocab + text merges)
# --------------------------------------------------------------------------------------


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def save_tokenizer(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], vocab_path: str, merges_path: str):
    enc = bytes_to_unicode()

    def s(b: bytes) -> str:
        return "".join(enc[x] for x in b)

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({s(v): k for k, v in vocab.items()}, f, ensure_ascii=False)
    with open(merges_path, "w", encoding="utf-8") as f:
        for x, y in merges:
            f.write(f"{s(x)} {s(y)}\n")


def load_tokenizer_files(vocab_path: str, merges_path: str) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    dec = {v: k for k, v in bytes_to_unicode().items()}

    def b(s: str) -> bytes:
        return bytes(dec[c] for c in s)

    with open(vocab_path, encoding="utf-8") as f:
        vocab = {int(i): b(tok) for tok, i in json.load(f).items()}
    merges = []
    with open(merges_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            x, y = line.split(" ")
            merges.append((b(x), b(y)))
    return vocab, merges


if __name__ == "__main__":
    import argparse
    import resource
    import time

    ap = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    ap.add_argument("input")
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--num-processes", type=int, default=None)
    args = ap.parse_args()

    t0 = time.time()
    counts = count_pretokens_file(args.input, args.special_tokens, args.num_processes)
    t1 = time.time()
    print(f"pre-tokenization: {t1 - t0:.1f}s, {len(counts):,} unique pre-tokens", flush=True)
    vocab, merges = train_bpe(args.input, args.vocab_size, args.special_tokens, pretoken_counts=counts)
    t2 = time.time()
    print(f"merges: {t2 - t1:.1f}s; total {t2 - t0:.1f}s")
    print(f"peak RSS (main process): {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
    save_tokenizer(vocab, merges, args.out_prefix + "-vocab.json", args.out_prefix + "-merges.txt")
    longest = max(vocab.values(), key=len)
    print(f"longest token ({len(longest)} bytes): {longest!r}")
