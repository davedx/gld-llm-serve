"""Tokenizer, ChatML formatter (exact parity with gld-llm eval/chat.py), and incremental UTF-8 detokenizer."""
from __future__ import annotations

import codecs
import re

from tokenizers import Tokenizer

from gld_serve.core.bundle import TokenizerSpec


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_BYTE_OF = {c: b for b, c in _bytes_to_unicode().items()}


class StreamingDetokenizer:
    """Exact incremental UTF-8 detokenizer for ByteLevel BPE.

    Incomplete multibyte UTF-8 sequences (e.g. Dutch/German umlauts split across BPE tokens)
    are held back until complete so streamed SSE deltas always concatenate cleanly.
    """

    def __init__(self, tok: GLDTokenizer):
        self._tok = tok
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def add(self, token_id: int) -> str:
        return self._dec.decode(self._tok.token_bytes(token_id))

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)


class GLDTokenizer:
    def __init__(self, spec: TokenizerSpec):
        self.spec = spec
        self._tok = Tokenizer.from_file(str(spec.path))
        self._tok.encode_special_tokens = True  # specials typed by users stay plain text (exact eval/chat.py parity)
        self.vocab_size = self._tok.get_vocab_size()
        self.bos_token_id = spec.bos_token_id
        self.eos_token_ids = set(spec.eos_token_ids)
        self.im_start_id = spec.im_start_id
        self.im_end_id = spec.im_end_id
        self._special_ids = {
            i for i, t in self._tok.get_added_tokens_decoder().items() if t.special
        }
        self._bytes_cache: dict[int, bytes] = {}
        self._nl_ids = self.encode_raw("\n")
        # Control tags valid inside assistant history (never allowed in untrusted user text)
        self._assistant_specials: dict[str, int] = {}
        for tag in ("<|think|>", "<|/think|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"):
            tid = self._tok.token_to_id(tag)
            if tid is not None:
                self._assistant_specials[tag] = int(tid)
        self._assistant_split_re = (
            re.compile("(" + "|".join(re.escape(k) for k in self._assistant_specials) + ")")
            if self._assistant_specials
            else None
        )

    def encode_raw(self, text: str) -> list[int]:
        """Encode plain text without interpreting special-token literals as control tokens."""
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def encode_assistant(self, text: str) -> list[int]:
        """Encode assistant content, preserving <|think|>/<tool_call> as true special IDs
        while keeping <|im_start|>/<|im_end|>/<|endoftext|> safely escaped as plain text."""
        if not self._assistant_split_re or not text:
            return self.encode_raw(text)
        out: list[int] = []
        for part in self._assistant_split_re.split(text):
            if not part:
                continue
            tid = self._assistant_specials.get(part)
            if tid is not None:
                out.append(tid)
            else:
                out.extend(self.encode_raw(part))
        return out

    def encode_prompt(self, text: str, add_bos: bool = True) -> list[int]:
        ids = self.encode_raw(text)
        if add_bos:
            return [self.bos_token_id] + ids
        return ids or [self.bos_token_id]

    def format_chat(
        self,
        messages: list[dict],
        *,
        budget: int | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Exact ChatML formatting matching gld-llm `eval/chat.py:prompt_ids`.

        Special-token strings typed inside user content remain ordinary text (injection-safe).
        If `budget` is given, oldest non-system turns are dropped whole; if the latest message
        alone exceeds `budget`, its body is left-trimmed while preserving its role header/footer.
        """
        if self.im_start_id is None or self.im_end_id is None:
            text = "\n\n".join(str(m.get("content", "")) for m in messages)
            ids = self.encode_prompt(text, add_bos=True)
            return ids[-budget:] if (budget is not None and len(ids) > budget) else ids

        s, e, nl = self.im_start_id, self.im_end_id, self._nl_ids
        turns: list[list[int]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content") or "")
            body_ids = self.encode_assistant(content) if role == "assistant" else self.encode_raw(content)
            turns.append([s] + self.encode_raw(role + "\n") + body_ids + [e] + nl)

        tail = ([s] + self.encode_raw("assistant\n")) if add_generation_prompt else []
        sys_n = 1 if messages and messages[0].get("role") == "system" else 0

        if budget is not None:
            while len(turns) - sys_n > 1 and 1 + sum(len(t) for t in turns) + len(tail) > budget:
                del turns[sys_n]
            over = 1 + sum(len(t) for t in turns) + len(tail) - budget
            if over > 0 and turns:
                head = 1 + len(self.encode_raw(str(messages[-1].get("role", "user")) + "\n"))
                foot = 1 + len(nl)
                body = turns[-1][head:-foot]
                turns[-1] = turns[-1][:head] + body[min(over, len(body)):] + turns[-1][-foot:]

        return [self.bos_token_id] + [tid for turn in turns for tid in turn] + tail

    def token_bytes(self, token_id: int) -> bytes:
        b = self._bytes_cache.get(token_id)
        if b is None:
            piece = self._tok.id_to_token(int(token_id)) or ""
            if token_id in self._special_ids or any(ch not in _BYTE_OF for ch in piece):
                b = piece.encode("utf-8")
            else:
                b = bytes(_BYTE_OF[ch] for ch in piece)
            self._bytes_cache[token_id] = b
        return b

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def new_stream(self) -> StreamingDetokenizer:
        return StreamingDetokenizer(self)
