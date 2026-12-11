"""Prepare Bitext conversations and split them by normalized instruction."""

import re
import unicodedata

import pandas as pd

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SEED = 42
SPLITS = ("train", "validation", "test")


def normalize_text(text: str) -> str:
    """Normalize Unicode and horizontal spacing while preserving line breaks."""
    text = unicodedata.normalize("NFC", text)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in lines).strip()


def instruction_key(text: str) -> str:
    """Group instructions that differ only in case or whitespace."""
    return " ".join(text.casefold().split())


def prepare_pairs(records: pd.DataFrame) -> pd.DataFrame:
    """Drop incomplete and duplicate pairs, preserving distinct responses."""
    pairs = records.dropna(subset=["instruction", "response"]).copy()
    for field in ("instruction", "response"):
        pairs[field] = pairs[field].map(normalize_text)
    pairs = pairs.loc[pairs["instruction"].ne("") & pairs["response"].ne("")]
    return pairs.drop_duplicates(subset=["instruction", "response"]).reset_index(drop=True)


def split_by_instruction(
    pairs: pd.DataFrame, seed: int = SEED
) -> dict[str, pd.DataFrame]:
    """Approximate 80/10/10 by rows without splitting an instruction group."""
    keys = pairs["instruction"].map(instruction_key)
    group_sizes = keys.value_counts(sort=False).sort_index().sample(frac=1, random_state=seed)
    if len(group_sizes) < len(SPLITS):
        raise ValueError("At least three distinct instruction groups are required.")

    row_totals = group_sizes.cumsum().tolist()
    train_end = min(
        range(1, len(group_sizes) - 1),
        key=lambda end: abs(row_totals[end - 1] - len(pairs) * 0.8),
    )
    validation_end = min(
        range(train_end + 1, len(group_sizes)),
        key=lambda end: abs(row_totals[end - 1] - len(pairs) * 0.9),
    )
    groups = (
        group_sizes.index[:train_end],
        group_sizes.index[train_end:validation_end],
        group_sizes.index[validation_end:],
    )
    return {
        name: pairs.loc[keys.isin(group)].reset_index(drop=True)
        for name, group in zip(SPLITS, groups, strict=True)
    }


def build_messages(instruction: str, response: str) -> list[dict[str, str]]:
    """Build a two-turn conversation in the format expected by chat templates."""
    return [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]


def load_tokenizer():
    """Load Qwen tokenizer files without downloading the model weights."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)


def format_conversations(pairs: pd.DataFrame, tokenizer) -> pd.DataFrame:
    """Add role-based messages and Qwen-rendered training text."""
    prepared = pairs.copy()
    prepared["messages"] = [
        build_messages(instruction, response)
        for instruction, response in zip(
            prepared["instruction"], prepared["response"], strict=True
        )
    ]
    prepared["text"] = tokenizer.apply_chat_template(
        prepared["messages"].tolist(), tokenize=False, add_generation_prompt=False
    )
    return prepared


def compare_token_lengths(texts: list[str], tokenizer) -> pd.DataFrame:
    """Compare whitespace counts with Qwen subword counts for the same texts."""
    token_ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    return pd.DataFrame({
        "whitespace": [len(text.split()) for text in texts],
        "qwen_subwords": [len(ids) for ids in token_ids],
    })
