"""Real Hugging Face `datasets` pullers for every stage of the LLM lifecycle.

Datasets pulled on demand (and cached locally in `data_cache/`):
1. Pre-training:       `roneneldan/TinyStories` (or `wikitext` / `wikitext-2-raw-v1`)
2. Supervised FT:      `yahma/alpaca-cleaned`
3. Preference (RLHF/DPO): `Anthropic/hh-rlhf`
4. Verifiable Math (RFT/GRPO): `openai/gsm8k` (`main`)

Every loader supports `max_samples` for fast local iteration on Apple Silicon / CPU
and includes an explicit `offline_fallback=True` option so unit tests and air-gapped
environments remain 100% reproducible.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from llm_handbook.tokenizer import ChatTokenizer


DEFAULT_CACHE_DIR = Path("data_cache")


def _try_load_hf_dataset(
    path: str,
    name: str | None = None,
    split: str = "train",
    max_samples: int = 1000,
    streaming: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Pull up to `max_samples` records from Hugging Face Hub, caching locally as JSONL."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{path}_{name or 'default'}_{split}_{max_samples}".replace("/", "__")
    cache_file = cache_dir / f"{safe_name}.jsonl"

    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    if streaming:
        ds = load_dataset(path, name, split=split, streaming=True)
        for idx, row in enumerate(ds):
            if idx >= max_samples:
                break
            rows.append(dict(row))
    else:
        ds = load_dataset(path, name, split=f"{split}[:{max_samples}]")
        rows = [dict(row) for row in ds]

    with cache_file.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


# ---------------------------------------------------------------------------
# 1. Pre-training Dataset (Packed Autoregressive Token Blocks)
# ---------------------------------------------------------------------------

_SYNTHETIC_PRETRAIN_CORPUS = [
    "Once upon a time, a curious student built a small transformer to understand how language models learn next-token probabilities.",
    "In autoregressive language modeling, each token is predicted conditioned on all preceding tokens in the context window.",
    "Rotary positional embeddings encode relative token distances by rotating query and key vectors in two-dimensional subspaces.",
    "Root mean square layer normalization stabilizes deep residual networks while avoiding mean-centering overhead.",
    "Scaling laws show that compute-optimal pre-training balances model parameter count and training token volume.",
    "A well-curated dataset improves downstream generalization more reliably than noisy web text alone.",
] * 40


class PackedPretrainDataset(Dataset):
    """Concatenates documents separated by EOS and chunks into fixed-length blocks."""

    def __init__(self, token_stream: list[int], seq_len: int) -> None:
        self.seq_len = seq_len
        n_blocks = len(token_stream) // seq_len
        if n_blocks == 0:
            # Pad short synthetic streams to at least 1 block
            padded = token_stream + [token_stream[-1]] * (seq_len - len(token_stream))
            self.blocks = torch.tensor([padded], dtype=torch.long)
        else:
            trimmed = token_stream[: n_blocks * seq_len]
            self.blocks = torch.tensor(trimmed, dtype=torch.long).view(n_blocks, seq_len)

    def __len__(self) -> int:
        return self.blocks.size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self.blocks[idx]
        return {"input_ids": ids, "labels": ids.clone()}


def load_pretrain_datasets(
    tokenizer: ChatTokenizer,
    dataset_name: str = "roneneldan/TinyStories",
    dataset_config: str | None = None,
    seq_len: int = 256,
    max_samples: int = 1000,
    val_fraction: float = 0.1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offline_fallback: bool = True,
) -> tuple[PackedPretrainDataset, PackedPretrainDataset, str]:
    """Pull pre-training text from Hugging Face and pack into train/val token blocks."""
    source_desc = f"hf:{dataset_name}"
    texts: list[str] = []
    try:
        rows = _try_load_hf_dataset(
            dataset_name,
            name=dataset_config,
            split="train",
            max_samples=max_samples,
            streaming=True,
            cache_dir=cache_dir,
        )
        for row in rows:
            txt = row.get("text") or row.get("story") or ""
            if txt.strip():
                texts.append(txt.strip())
    except Exception as exc:
        if not offline_fallback:
            raise
        source_desc = f"offline-fallback ({type(exc).__name__})"
        texts = list(_SYNTHETIC_PRETRAIN_CORPUS)

    token_stream: list[int] = []
    for text in texts:
        token_stream.extend(tokenizer.encode(text, add_eos=True))

    split_idx = max(seq_len, int(len(token_stream) * (1.0 - val_fraction)))
    train_tokens = token_stream[:split_idx]
    val_tokens = token_stream[split_idx:] or token_stream[:seq_len]

    return (
        PackedPretrainDataset(train_tokens, seq_len=seq_len),
        PackedPretrainDataset(val_tokens, seq_len=seq_len),
        source_desc,
    )


# ---------------------------------------------------------------------------
# 2. Supervised Fine-Tuning (SFT) Dataset (Instruction + Assistant-Only Loss)
# ---------------------------------------------------------------------------

_SYNTHETIC_SFT_ROWS = [
    {
        "instruction": "Explain why SFT masks prompt tokens from the cross-entropy loss.",
        "input": "",
        "output": "SFT masks prompt tokens with -100 so gradients only optimize the assistant's response distribution rather than wasting capacity memorizing user prompts.",
    },
    {
        "instruction": "Summarize the difference between pre-training and supervised fine-tuning.",
        "input": "",
        "output": "Pre-training learns broad world knowledge via next-token prediction over raw corpora, whereas SFT aligns the model to follow instructions using curated prompt-response pairs.",
    },
    {
        "instruction": "Compute the sum of 14 and 29.",
        "input": "",
        "output": "14 + 29 = 43.",
    },
    {
        "instruction": "Define RMSNorm in one sentence.",
        "input": "",
        "output": "RMSNorm rescales activations by their root mean square without subtracting the mean, improving training efficiency and stability.",
    },
] * 25


class SFTDataset(Dataset):
    """Instruction-tuning dataset with assistant-only label masking."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        tokenizer: ChatTokenizer,
        max_seq_len: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []
        for row in rows:
            ex = tokenizer.encode_sft_example(
                instruction=row.get("instruction", ""),
                user_input=row.get("input", ""),
                response=row.get("output", ""),
                max_seq_len=max_seq_len,
            )
            # Keep only examples that have at least 1 supervised assistant token
            if any(lbl != -100 for lbl in ex.labels[1:]):
                self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        ex = self.examples[idx]
        return {"input_ids": ex.input_ids, "labels": ex.labels}


def make_sft_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, labels, attn_mask = [], [], []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad_n)
            labels.append(item["labels"] + [-100] * pad_n)
            attn_mask.append([1] * len(item["input_ids"]) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }

    return collate


def load_sft_datasets(
    tokenizer: ChatTokenizer,
    dataset_name: str = "yahma/alpaca-cleaned",
    max_seq_len: int = 256,
    max_samples: int = 500,
    val_fraction: float = 0.1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offline_fallback: bool = True,
) -> tuple[SFTDataset, SFTDataset, str]:
    source_desc = f"hf:{dataset_name}"
    try:
        rows = _try_load_hf_dataset(
            dataset_name,
            split="train",
            max_samples=max_samples,
            streaming=True,
            cache_dir=cache_dir,
        )
    except Exception as exc:
        if not offline_fallback:
            raise
        source_desc = f"offline-fallback ({type(exc).__name__})"
        rows = list(_SYNTHETIC_SFT_ROWS[:max_samples])

    split_idx = max(1, int(len(rows) * (1.0 - val_fraction)))
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:] or rows[: max(1, min(16, len(rows)))]
    return (
        SFTDataset(train_rows, tokenizer, max_seq_len=max_seq_len),
        SFTDataset(val_rows, tokenizer, max_seq_len=max_seq_len),
        source_desc,
    )


# ---------------------------------------------------------------------------
# 3. Preference Dataset (RLHF Reward Modeling, PPO Prompts, and DPO)
# ---------------------------------------------------------------------------

@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str


_SYNTHETIC_PREFERENCES = [
    PreferencePair(
        prompt="How can I improve the reliability of my Python unit tests?",
        chosen="Keep unit tests deterministic by seeding random generators, isolating external I/O with mocks, testing edge cases explicitly, and running them in CI on every commit.",
        rejected="Just skip writing tests and check if the code looks okay by eye.",
    ),
    PreferencePair(
        prompt="Explain the role of the KL penalty in RLHF.",
        chosen="The KL divergence penalty constrains the RL policy to stay close to the reference SFT policy, mitigating reward hacking and preserving linguistic fluency.",
        rejected="KL penalty makes the model ignore the reward model completely.",
    ),
    PreferencePair(
        prompt="What is the advantage of LoRA over full fine-tuning?",
        chosen="LoRA freezes pretrained weights and trains low-rank adapter matrices, dramatically reducing optimizer memory while matching full fine-tuning quality on many tasks.",
        rejected="LoRA deletes half the layers of the transformer to make it smaller.",
    ),
] * 25


def _parse_hh_rlhf_pair(chosen_text: str, rejected_text: str) -> PreferencePair | None:
    """Split Anthropic/hh-rlhf dialogue into shared prompt + final assistant responses."""
    marker = "\n\nAssistant:"
    c_idx = chosen_text.rfind(marker)
    r_idx = rejected_text.rfind(marker)
    if c_idx == -1 or r_idx == -1:
        return None
    prompt = chosen_text[:c_idx].replace("\n\nHuman:", "\nUser:").replace("\n\nAssistant:", "\nAssistant:").strip()
    chosen_resp = chosen_text[c_idx + len(marker) :].strip()
    rejected_resp = rejected_text[r_idx + len(marker) :].strip()
    if not prompt or not chosen_resp or not rejected_resp:
        return None
    return PreferencePair(prompt=prompt, chosen=chosen_resp, rejected=rejected_resp)


class PreferenceDataset(Dataset):
    """Dataset of (prompt, chosen, rejected) tokenized sequences for Reward Model & DPO."""

    def __init__(
        self,
        pairs: list[PreferencePair],
        tokenizer: ChatTokenizer,
        max_seq_len: int = 256,
    ) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.items: list[dict[str, list[int]]] = []
        for pair in pairs:
            c_ex = tokenizer.encode_sft_example(pair.prompt, pair.chosen, max_seq_len=max_seq_len)
            r_ex = tokenizer.encode_sft_example(pair.prompt, pair.rejected, max_seq_len=max_seq_len)
            if any(x != -100 for x in c_ex.labels[1:]) and any(x != -100 for x in r_ex.labels[1:]):
                self.items.append(
                    {
                        "chosen_ids": c_ex.input_ids,
                        "chosen_labels": c_ex.labels,
                        "rejected_ids": r_ex.input_ids,
                        "rejected_labels": r_ex.labels,
                        "prompt_ids": c_ex.input_ids[: c_ex.prompt_len],
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.items[idx]


def make_preference_collate_fn(pad_token_id: int):
    def _pad(seqs: list[list[int]], pad_val: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        ids, mask = [], []
        for s in seqs:
            pad_n = max_len - len(s)
            ids.append(s + [pad_val] * pad_n)
            mask.append([1] * len(s) + [0] * pad_n)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        c_ids, c_mask = _pad([b["chosen_ids"] for b in batch], pad_token_id)
        c_lbl, _ = _pad([b["chosen_labels"] for b in batch], -100)
        r_ids, r_mask = _pad([b["rejected_ids"] for b in batch], pad_token_id)
        r_lbl, _ = _pad([b["rejected_labels"] for b in batch], -100)
        return {
            "chosen_ids": c_ids,
            "chosen_mask": c_mask,
            "chosen_labels": c_lbl,
            "rejected_ids": r_ids,
            "rejected_mask": r_mask,
            "rejected_labels": r_lbl,
        }

    return collate


def load_preference_datasets(
    tokenizer: ChatTokenizer,
    dataset_name: str = "Anthropic/hh-rlhf",
    max_seq_len: int = 256,
    max_samples: int = 400,
    val_fraction: float = 0.1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offline_fallback: bool = True,
) -> tuple[PreferenceDataset, PreferenceDataset, list[str], str]:
    """Pull human preference pairs and return (train_ds, val_ds, raw_prompts, source_desc)."""
    source_desc = f"hf:{dataset_name}"
    pairs: list[PreferencePair] = []
    try:
        rows = _try_load_hf_dataset(
            dataset_name,
            split="train",
            max_samples=max_samples,
            streaming=True,
            cache_dir=cache_dir,
        )
        for row in rows:
            parsed = _parse_hh_rlhf_pair(row.get("chosen", ""), row.get("rejected", ""))
            if parsed is not None:
                pairs.append(parsed)
    except Exception as exc:
        if not offline_fallback:
            raise
        source_desc = f"offline-fallback ({type(exc).__name__})"
        pairs = list(_SYNTHETIC_PREFERENCES[:max_samples])

    if not pairs:
        pairs = list(_SYNTHETIC_PREFERENCES[:max_samples])

    split_idx = max(1, int(len(pairs) * (1.0 - val_fraction)))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:] or pairs[: max(1, min(16, len(pairs)))]
    prompts = [p.prompt for p in train_pairs]
    return (
        PreferenceDataset(train_pairs, tokenizer, max_seq_len=max_seq_len),
        PreferenceDataset(val_pairs, tokenizer, max_seq_len=max_seq_len),
        prompts,
        source_desc,
    )


# ---------------------------------------------------------------------------
# 4. Verifiable Math Reasoning Dataset (GSM8K for RFT / RLOO / GRPO)
# ---------------------------------------------------------------------------

@dataclass
class MathProblem:
    question: str
    solution: str
    ground_truth: str


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K `#### 42` or `<answer>42</answer>` format."""
    tag_match = re.search(r"<answer>\s*([-+]?\d+(?:,\d+)*(?:\.\d+)?)\s*</answer>", text, re.IGNORECASE)
    if tag_match:
        return tag_match.group(1).replace(",", "")
    hash_match = re.search(r"####\s*([-+]?\d+(?:,\d+)*(?:\.\d+)?)", text)
    if hash_match:
        return hash_match.group(1).replace(",", "")
    # Fallback: last number in text
    nums = re.findall(r"[-+]?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _build_synthetic_math_problems(n: int = 120) -> list[MathProblem]:
    problems: list[MathProblem] = []
    for i in range(n):
        a = (i * 7 + 3) % 25 + 2
        b = (i * 5 + 4) % 20 + 1
        if i % 3 == 0:
            ans = a + b
            q = f"A baker makes {a} loaves of bread in the morning and {b} more in the afternoon. How many loaves did the baker make in total?"
            sol = f"<reasoning>Add {a} + {b} = {ans}.</reasoning>\n<answer>{ans}</answer>"
        elif i % 3 == 1:
            ans = a * b
            q = f"There are {a} boxes with {b} notebooks in each box. How many notebooks are there altogether?"
            sol = f"<reasoning>Multiply {a} * {b} = {ans}.</reasoning>\n<answer>{ans}</answer>"
        else:
            total = a + b
            ans = a
            q = f"Sam had {total} marbles and gave {b} marbles to a friend. How many marbles does Sam have left?"
            sol = f"<reasoning>Subtract {total} - {b} = {ans}.</reasoning>\n<answer>{ans}</answer>"
        problems.append(MathProblem(question=q, solution=sol, ground_truth=str(ans)))
    return problems


def load_math_reasoning_dataset(
    dataset_name: str = "openai/gsm8k",
    dataset_config: str = "main",
    max_samples: int = 200,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    offline_fallback: bool = True,
) -> tuple[list[MathProblem], str]:
    """Pull GSM8K verifiable math problems from Hugging Face Hub."""
    source_desc = f"hf:{dataset_name}/{dataset_config}"
    problems: list[MathProblem] = []
    try:
        rows = _try_load_hf_dataset(
            dataset_name,
            name=dataset_config,
            split="train",
            max_samples=max_samples,
            streaming=True,
            cache_dir=cache_dir,
        )
        for row in rows:
            q = row.get("question", "").strip()
            a = row.get("answer", "").strip()
            gt = extract_gsm8k_answer(a)
            if q and gt is not None:
                problems.append(MathProblem(question=q, solution=a, ground_truth=gt))
    except Exception as exc:
        if not offline_fallback:
            raise
        source_desc = f"offline-fallback ({type(exc).__name__})"
        problems = _build_synthetic_math_problems(max_samples)

    if not problems:
        problems = _build_synthetic_math_problems(max_samples)
    return problems, source_desc
