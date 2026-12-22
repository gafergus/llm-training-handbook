"""Real BPE tokenizer wrapper with chat templates and assistant-only loss masking.

Uses OpenAI's `tiktoken` GPT-2 BPE vocabulary (50,257 tokens) by default.
Falls back to a deterministic byte-level tokenizer only if `tiktoken` cannot load
its BPE merge table (e.g. in an air-gapped environment without cached tiktoken files).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ChatExample:
    """Encoded chat turn with assistant-only supervision mask."""

    input_ids: list[int]
    labels: list[int]  # -100 on prompt/system tokens, token IDs on assistant response tokens
    prompt_len: int


class ChatTokenizer:
    """BPE tokenizer supporting pre-training, SFT chat formatting, and RL rollouts."""

    def __init__(self, encoding_name: str = "gpt2", allow_byte_fallback: bool = True) -> None:
        self.encoding_name = encoding_name
        self._enc = None
        try:
            import tiktoken

            self._enc = tiktoken.get_encoding(encoding_name)
            self.vocab_size: int = self._enc.n_vocab
            self.eos_token_id: int = self._enc.eot_token
            self.pad_token_id: int = self._enc.eot_token
            self.backend: str = f"tiktoken:{encoding_name}"
        except Exception:
            if not allow_byte_fallback:
                raise
            # Deterministic UTF-8 byte-level fallback (vocab 257: 0..255 bytes + 256 EOS)
            self.vocab_size = 257
            self.eos_token_id = 256
            self.pad_token_id = 256
            self.backend = "byte-fallback"

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        if self._enc is not None:
            ids = self._enc.encode(text, disallowed_special=())
        else:
            ids = list(text.encode("utf-8"))
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        # Strip trailing EOS/PAD tokens for cleaner display
        clean = [int(i) for i in ids if int(i) != self.eos_token_id]
        if self._enc is not None:
            return self._enc.decode(clean)
        return bytes([i for i in clean if 0 <= i < 256]).decode("utf-8", errors="replace")

    @staticmethod
    def format_prompt(instruction: str, user_input: str = "", system: str | None = None) -> str:
        parts: list[str] = []
        if system:
            parts.append(f"### System:\n{system.strip()}\n")
        if user_input.strip():
            parts.append(f"### Instruction:\n{instruction.strip()}\n\n### Input:\n{user_input.strip()}\n")
        else:
            parts.append(f"### Instruction:\n{instruction.strip()}\n")
        parts.append("### Response:\n")
        return "\n".join(parts)

    def encode_sft_example(
        self,
        instruction: str,
        response: str,
        user_input: str = "",
        system: str | None = None,
        max_seq_len: int = 256,
    ) -> ChatExample:
        """Encode prompt + response and mask prompt tokens with -100 in labels."""
        prompt_text = self.format_prompt(instruction, user_input=user_input, system=system)
        prompt_ids = self.encode(prompt_text, add_eos=False)
        response_ids = self.encode(response.strip(), add_eos=True)

        full_ids = (prompt_ids + response_ids)[:max_seq_len]
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = ([-100] * prompt_len) + full_ids[prompt_len:]
        return ChatExample(input_ids=full_ids, labels=labels, prompt_len=prompt_len)

    def pad_batch(
        self,
        sequences: list[list[int]],
        pad_value: int | None = None,
        left_pad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad a list of token ID sequences into (input_ids, attention_mask)."""
        pad_id = self.pad_token_id if pad_value is None else pad_value
        max_len = max(len(s) for s in sequences)
        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        for s in sequences:
            pad_n = max_len - len(s)
            if left_pad:
                batch_ids.append([pad_id] * pad_n + s)
                batch_mask.append([0] * pad_n + [1] * len(s))
            else:
                batch_ids.append(s + [pad_id] * pad_n)
                batch_mask.append([1] * len(s) + [0] * pad_n)
        return torch.tensor(batch_ids, dtype=torch.long), torch.tensor(batch_mask, dtype=torch.long)
