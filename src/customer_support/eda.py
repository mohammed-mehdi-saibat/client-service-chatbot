"""Load and profile the pinned Bitext customer support dataset."""

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset
from matplotlib.figure import Figure

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
REVISION = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
EXPECTED_COLUMNS = {"flags", "instruction", "category", "intent", "response"}
TEXT_COLUMNS = ["instruction", "response"]
LABEL_COLUMNS = ["category", "intent"]


def load_bitext() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the pinned revision and verify its published schema and split."""
    dataset = load_dataset(DATASET_ID, revision=REVISION)
    split_sizes = {name: len(split) for name, split in dataset.items()}
    if split_sizes != {"train": 26_872}:
        raise ValueError(f"Unexpected Bitext split sizes: {split_sizes}")

    source = dataset["train"]
    schema = {name: feature.dtype for name, feature in source.features.items()}
    if set(schema) != EXPECTED_COLUMNS or set(schema.values()) != {"string"}:
        raise ValueError(f"Unexpected Bitext schema: {schema}")

    return (
        source.to_pandas(),
        pd.Series(split_sizes, name="rows"),
        pd.Series(schema, name="source type"),
    )


def summarize_labels(records: pd.DataFrame) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Count labels, including nulls, and cross-tabulate complete labels."""
    counts = {
        label: records[label].value_counts(dropna=False).rename("rows")
        for label in LABEL_COLUMNS
    }
    complete = records.dropna(subset=LABEL_COLUMNS)
    return counts, pd.crosstab(complete["category"], complete["intent"])


def plot_category_counts(counts: pd.Series) -> Figure:
    """Plot category frequencies."""
    axis = counts.dropna().sort_values().plot.barh(figsize=(8, 4), xlabel="Rows")
    axis.set_title("Examples by category")
    axis.figure.tight_layout()
    return axis.figure


def find_blank_fields(records: pd.DataFrame) -> pd.DataFrame:
    """Identify empty and whitespace-only strings."""
    return records.apply(lambda column: column.str.fullmatch(r"\s*", na=False))


def summarize_missing_values(
    records: pd.DataFrame, blank: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Report field-level missingness and count incomplete pairs."""
    null = records.isna()
    summary = pd.DataFrame({"null": null.sum(), "blank": blank.sum()})
    incomplete = (null[TEXT_COLUMNS] | blank[TEXT_COLUMNS]).any(axis=1)
    return summary, int(incomplete.sum())


def measure_text_lengths(records: pd.DataFrame) -> pd.DataFrame:
    """Measure character lengths for non-null instructions and responses."""
    return records[TEXT_COLUMNS].apply(lambda column: column.str.len()).astype(float)


def plot_text_lengths(lengths: pd.DataFrame) -> Figure:
    """Plot instruction and response character distributions."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for field, axis in zip(TEXT_COLUMNS, axes):
        lengths[field].plot.hist(ax=axis, bins=30, title=field)
        axis.set_xlabel("Characters")
        axis.set_ylabel("Rows")
    figure.tight_layout()
    return figure


def summarize_duplicates(
    records: pd.DataFrame, blank: pd.DataFrame
) -> tuple[pd.Series, pd.DataFrame]:
    """Count exact duplicates and show examples of repeated instructions."""
    complete = records.loc[
        records[TEXT_COLUMNS].notna().all(axis=1) & ~blank[TEXT_COLUMNS].any(axis=1)
    ]
    variants = complete.groupby("instruction").agg(
        responses=("response", "nunique"),
        intents=("intent", "nunique"),
        categories=("category", "nunique"),
    )
    multiple_responses = variants["responses"].gt(1)
    conflicting_labels = variants[["intents", "categories"]].gt(1).any(axis=1)
    counts = pd.Series(
        {
            "Extra exact rows": int(records.duplicated().sum()),
            "Extra exact instruction/response pairs": int(
                complete.duplicated(subset=TEXT_COLUMNS).sum()
            ),
            "Instructions with multiple responses": int(multiple_responses.sum()),
            "Instructions with multiple intent or category labels": int(
                conflicting_labels.sum()
            ),
        },
        name="count",
    )
    review_instructions = variants.index[conflicting_labels | multiple_responses][:3]
    examples = complete.loc[
        complete["instruction"].isin(review_instructions),
        ["instruction", *LABEL_COLUMNS, "response"],
    ].sort_values("instruction").head(12)
    return counts, examples
