"""Byte-level BPE tokenizer: encode / decode with a trained vocab + merges."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import regex as re

from cs336_basics.bpe import PAT, load_tokenizer_files


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(vocab)
        self.special_tokens = list(special_tokens or [])
        inv = {v: k for k, v in self.vocab.items()}
        for tok in self.special_tokens:
            b = tok.encode("utf-8")
            if b not in inv:
                new_id = max(self.vocab) + 1 if self.vocab else 0
                self.vocab[new_id] = b
                inv[b] = new_id
        self.token_to_id: dict[bytes, int] = inv

        # Merge rank in id-space: (id_a, id_b) -> (rank, merged_id). Lower rank = applied earlier.
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a, b) in enumerate(merges):
            ia, ib, im = inv.get(a), inv.get(b), inv.get(a + b)
            if ia is None or ib is None or im is None:
                continue
            self.merge_ranks.setdefault((ia, ib), (rank, im))

        self.byte_ids = [inv[bytes([i])] for i in range(256)]
        self._pat = re.compile(PAT)
        if self.special_tokens:
            # Longest first, so that overlapping specials match the longest one.
            toks = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(t) for t in toks) + ")")
        else:
            self._special_re = None
        self._special_set = set(self.special_tokens)
        self._cache: dict[str, tuple[int, ...]] = {}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        vocab, merges = load_tokenizer_files(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens)

    # ----------------------------------------------------------------------------------

    def _bpe(self, pretoken: str) -> tuple[int, ...]:
        cached = self._cache.get(pretoken)
        if cached is not None:
            return cached
        ids = [self.byte_ids[b] for b in pretoken.encode("utf-8")]
        ranks = self.merge_ranks
        while len(ids) >= 2:
            # Find the applicable merge with the lowest rank.
            best_rank, best_i, best_new = None, -1, -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r[0] < best_rank):
                    best_rank, best_i, best_new = r[0], i, r[1]
            if best_rank is None:
                break
            a, b = ids[best_i], ids[best_i + 1]
            # Apply that merge everywhere in the word (left to right).
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(best_new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        result = tuple(ids)
        if len(self._cache) < 1_000_000:
            self._cache[pretoken] = result
        return result

    def _encode_plain(self, text: str, out: list[int]) -> None:
        for m in self._pat.finditer(text):
            out.extend(self._bpe(m.group()))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        if self._special_re is None:
            self._encode_plain(text, out)
            return out
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self._special_set:
                out.append(self.token_to_id[part.encode("utf-8")])
            else:
                self._encode_plain(part, out)
        return out

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode a stream of strings (e.g. lines of a file) with bounded memory.

        Text is buffered and only flushed up to a "safe" cut point so that no pre-token or
        special token straddles a flush boundary: we cut right before the last whitespace run
        that is followed by a non-space (the regex never merges across such a boundary except
        the leading-space attachment, which we keep with the following text).
        """
        buf = ""
        for chunk in iterable:
            buf += chunk
            if len(buf) < 1 << 16:
                continue
            cut = self._safe_cut(buf)
            if cut > 0:
                yield from self.encode(buf[:cut])
                buf = buf[cut:]
        if buf:
            yield from self.encode(buf)

    def _safe_cut(self, buf: str) -> int:
        # Prefer cutting right after a special token (always a hard boundary).
        if self._special_re is not None:
            last = None
            for m in self._special_re.finditer(buf):
                last = m
            if last is not None and last.end() < len(buf):
                return last.end()
        # Otherwise cut before a newline that is followed by a non-whitespace character and preceded
        # by a non-whitespace character: "\n" then becomes its own pre-token boundary either way.
        i = len(buf) - 2
        while i > 0:
            if buf[i] == "\n" and not buf[i - 1].isspace() and not buf[i + 1].isspace():
                return i
            i -= 1
        return 0

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
