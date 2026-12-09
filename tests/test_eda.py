"""Test EDA functions with small, local inputs."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from customer_support import eda


class TestDatasetLoading(unittest.TestCase):
    @patch.object(eda, "load_dataset")
    def test_loads_pinned_revision_and_reports_schema(self, load_dataset):
        source = Mock()
        source.__len__ = Mock(return_value=26_872)
        source.features = {
            name: SimpleNamespace(dtype="string") for name in eda.EXPECTED_COLUMNS
        }
        load_dataset.return_value = {"train": source}

        records, sizes, schema = eda.load_bitext()

        load_dataset.assert_called_once_with(eda.DATASET_ID, revision=eda.REVISION)
        self.assertIs(records, source.to_pandas.return_value)
        self.assertEqual(sizes.to_dict(), {"train": 26_872})
        self.assertEqual(schema.to_dict(), dict.fromkeys(eda.EXPECTED_COLUMNS, "string"))

    @patch.object(eda, "load_dataset", return_value={"train": []})
    def test_rejects_unexpected_split_size(self, _load_dataset):
        with self.assertRaisesRegex(ValueError, "split sizes"):
            eda.load_bitext()


class TestProfiling(unittest.TestCase):
    def setUp(self):
        self.records = pd.DataFrame(
            [
                ("B", "Cancel my order", "ORDER", "cancel", "Open your orders."),
                ("B", "Cancel my order", "ORDER", "cancel", "Open your orders."),
                ("I", "Cancel my order", "REFUND", "refund", "Contact support."),
                ("B", "   ", "ORDER", "cancel", None),
                ("B", "Track my order", None, "track", " "),
            ],
            columns=["flags", "instruction", "category", "intent", "response"],
        )

    def test_label_counts_include_null_labels(self):
        counts, table = eda.summarize_labels(self.records)
        self.assertEqual(counts["category"].sum(), len(self.records))
        self.assertEqual(counts["category"]["ORDER"], 3)
        self.assertEqual(table.loc["ORDER", "cancel"], 3)
        self.assertEqual(table.to_numpy().sum(), 4)

    def test_missing_values_distinguish_nulls_and_blanks(self):
        blank = eda.find_blank_fields(self.records)
        summary, incomplete = eda.summarize_missing_values(self.records, blank)
        self.assertEqual(summary.loc["response"].to_dict(), {"null": 1, "blank": 1})
        self.assertEqual(summary.loc["instruction", "blank"], 1)
        self.assertEqual(incomplete, 2)

    def test_duplicate_counts_exclude_incomplete_pairs(self):
        blank = eda.find_blank_fields(self.records)
        counts, examples = eda.summarize_duplicates(self.records, blank)
        self.assertEqual(counts.tolist(), [1, 1, 1, 1])
        self.assertEqual(examples["instruction"].unique().tolist(), ["Cancel my order"])

    def test_text_lengths_preserve_nulls(self):
        lengths = eda.measure_text_lengths(self.records)
        self.assertEqual(lengths.loc[0, "instruction"], len("Cancel my order"))
        self.assertTrue(pd.isna(lengths.loc[3, "response"]))
        self.assertEqual(lengths.loc[4, "response"], 1)


