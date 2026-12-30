#!/usr/bin/env python3
"""
make_paper_all.py

Generate publication-oriented tables, statistics, diagnostics, and figures from
JSONL experiment results for LOW / IN / HIGH range classification.

Python >= 3.10

Use --boundary-only with the usual inputs to generate just Tables S4 and S5.
S4 uses manuscript Figures 1 and 2 (script Figures 3 and 4 overall).
S5 pools prompts. Blank estimates indicate no observations.

Performance note:
    Bootstrap calculations, including Figure 4 item resampling, are vectorized
    with NumPy to avoid millions of Python-level bootstrap iterations.

Required packages:
    pandas
    numpy
    scipy
    matplotlib
    openpyxl

Example:
    python make_paper_all.py --input logit_long_format.jsonl
        --gemma-input logit_long_format_gemma4.jsonl
        --raw-dir data/processed/logit --output-dir paper_results

Run the example as a single command. The raw root uses the same model
subdirectories and logits_en.jsonl / logits_ja.jsonl names as make_table.py.
For example, --raw-log Qwen3-1.7B logit.tar.gz overrides that model's directory.
With --allow-missing-raw, missing model directories yield blank Table 2 cells.
Incomplete logs supplied for a model raise an error.

Table 2 uses the same rows as the main analysis. Whole generated responses
are scored from top_k.generated_text after stripping surrounding whitespace.
LOW, IN and HIGH alone qualify as format-compliant. Accuracy counts format
failures as incorrect and averages within item-label cells, then across cells.

Notes
-----
1. The primary performance metric is item-and-label macro accuracy:
   accuracy is first calculated within each item_id × true_label cell, then
   averaged equally across available cells.
2. Accuracy confidence intervals and accuracy-difference confidence intervals
   use a cluster bootstrap with item_id as the resampling unit.
3. Model-level paired hypothesis tests use a two-sided item-level sign-flip
   permutation test. Individual laboratory-item analyses are descriptive only
   and do not report hypothesis-test p-values or multiplicity adjustments.
4. Paired comparisons distinguish reference-range variants explicitly. Records are
   matched using item_id × reference_min × reference_max, together with model,
   language/condition, point, true label, and any comparison-specific columns.
5. Effect differences are stored internally on the 0–1 scale. Display columns
   ending in "_pp" are percentage-point differences (100 × difference).
6. normalized_position is a relative position within each item's reference
   interval. It is not an absolute clinical distance or a measure of clinical
   importance.
"""

from __future__ import annotations

import argparse
import tarfile
import json
import logging
import math
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


LABEL_ORDER = ["LOW", "IN", "HIGH"]
LANGUAGE_ORDER = ["en", "ja"]
CONDITION_ORDER = [
    "no_name_no_unit",
    "no_name_with_unit",
    "with_name_no_unit",
    "with_name_with_unit",
]
CONDITION_LABELS = {
    "no_name_no_unit": "No name, no unit",
    "no_name_with_unit": "No name, with unit",
    "with_name_no_unit": "With name, no unit",
    "with_name_with_unit": "With name, with unit",
}
PROMPT_SUFFIX_TO_CONDITION = {
    "no_unit": "no_name_no_unit",
    "with_unit": "no_name_with_unit",
    "with_name_no_unit": "with_name_no_unit",
    "with_name_unit": "with_name_with_unit",
}
REQUIRED_COLUMNS = {
    "model_size",
    "language",
    "prompt_type",
    "item_id",
    "point",
    "reference_min",
    "reference_max",
    "true_label",
    "predicted_label",
    "correct",
    "logprobs",
}
PAIR_BASE = ["model_size", "item_id", "reference_min", "reference_max", "point", "true_label"]
EPS = 1e-12

EXCLUDED_ITEM_IDS = {
    "総ビリルビン",
    "直接ビリルビン",
    "赤沈",
    "プロトロンビン時間（比）",
}


@dataclass
class Diagnostics:
    """Container for input and preprocessing diagnostics."""

    files: list[str]
    raw_records: int = 0
    invalid_json_records: int = 0
    missing_required_records: int = 0
    invalid_label_records: int = 0
    invalid_numeric_records: int = 0
    zero_width_reference_records: int = 0
    duplicate_records: int = 0
    missing_value_counts: dict[str, int] | None = None
    unmatched_pairs: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.missing_value_counts is None:
            self.missing_value_counts = {}
        if self.unmatched_pairs is None:
            self.unmatched_pairs = {}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Generate paper Results tables and figures from JSONL files."
    )
    parser.add_argument("--input", default="logit_long_format.jsonl",
                        help="Qwen3 long-format JSONL file or directory.")
    parser.add_argument("--gemma-input", default="logit_long_format_gemma4.jsonl",
                        help="Gemma 4 long-format JSONL file or directory.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/processed/logit"))
    parser.add_argument("--raw-log", nargs=2, action="append", default=[],
                        metavar=("MODEL", "PATH"),
                        help="Override a model's raw logs with a directory, JSONL, "
                             "or tar.gz. Repeat for separate language files.")
    parser.add_argument("--allow-missing-raw", action="store_true",
                        help="Emit N/A for Table 2 models with no raw logs.")
    parser.add_argument("--output-dir", default="paper_results")
    parser.add_argument("--combine-figures", action=argparse.BooleanOptionalAction,
                        default=True, help="Write combined Figures 3, 4 and 6.")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=100_000,
        help=(
            "Monte Carlo sign-flip permutations for model-level paired tests. "
            "Tests with <=20 non-zero item effects are enumerated exactly."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boundary-only", action="store_true", help="Generate only Tables S4 and S5.")
    parser.add_argument("--n-bins", type=int, default=30)
    parser.add_argument("--min-normalized-position", type=float, default=-0.5)
    parser.add_argument("--max-normalized-position", type=float, default=1.5)
    parser.add_argument("--min-items-per-bin", type=int, default=5)
    parser.add_argument(
        "--figure3-series",
        choices=["language", "condition"],
        default="condition",
        help="Series shown in Figure 3. Panels are always models.",
    )
    parser.add_argument(
        "--figure4-series",
        choices=["language", "condition"],
        default="condition",
        help="Grouping used for Figure 4 outputs.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Number of JSONL records processed per chunk.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG resolution.",
    )
    parser.add_argument(
        "--forest-language",
        choices=["pooled", "en", "ja"],
        default="pooled",
        help="Language subset for Figure 6 forest plots.",
    )
    parser.add_argument(
        "--item-name-map",
        type=str,
        default=None,
        help=(
            "Optional CSV mapping item_id to English display names. "
            "Required columns: item_id,item_display_name."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow overwriting existing outputs.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    args = parser.parse_args()

    if args.combine_figures and args.figure3_series != "condition":
        parser.error("Combined Figure 3 requires --figure3-series condition; "
                     "use --no-combine-figures for language series.")
    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be at least 100.")
    if args.n_permutations < 1000:
        parser.error("--n-permutations must be at least 1000.")
    if args.n_bins < 2:
        parser.error("--n-bins must be at least 2.")
    if args.min_normalized_position >= args.max_normalized_position:
        parser.error("--min-normalized-position must be smaller than the maximum.")
    if args.min_items_per_bin < 1:
        parser.error("--min-items-per-bin must be >= 1.")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be >= 1.")
    return args

def load_item_name_map(path: str | None) -> dict[str, str]:
    """Load item_id to display-name mapping from CSV."""

    if path is None:
        return {}

    mapping_df = pd.read_csv(path)

    required = {"item_id", "item_display_name"}
    missing = required - set(mapping_df.columns)

    if missing:
        raise ValueError(
            "Item-name mapping CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    if mapping_df["item_id"].duplicated().any():
        duplicated = (
            mapping_df.loc[
                mapping_df["item_id"].duplicated(keep=False),
                "item_id",
            ]
            .astype(str)
            .unique()
            .tolist()
        )
        raise ValueError(
            "Duplicate item_id values in item-name mapping: "
            + ", ".join(duplicated)
        )

    return dict(
        zip(
            mapping_df["item_id"].astype(str),
            mapping_df["item_display_name"].astype(str),
        )
    )

def setup_logging(level: str) -> None:
    """Configure console logging."""

    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def discover_input_files(input_path: Path) -> list[Path]:
    """Return input JSONL files in deterministic order."""

    if input_path.is_file():
        if input_path.suffix.lower() != ".jsonl":
            raise ValueError(f"Input file must have .jsonl extension: {input_path}")
        return [input_path.resolve()]
    if input_path.is_dir():
        files = sorted(p.resolve() for p in input_path.glob("*.jsonl") if p.is_file())
        if not files:
            raise FileNotFoundError(
                f"No .jsonl files found directly under directory: {input_path}"
            )
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def ensure_output_dirs(root: Path) -> dict[str, Path]:
    """Create and return the required output directory structure."""

    paths = {
        "root": root,
        "table_csv": root / "tables" / "csv",
        "table_excel": root / "tables" / "excel",
        "statistics": root / "tables" / "statistics",
        "figure_png": root / "figures" / "png",
        "figure_pdf": root / "figures" / "pdf",
        "figure_svg": root / "figures" / "svg",
        "diagnostics": root / "diagnostics",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def report_overwrite(path: Path, overwrite: bool) -> None:
    """Log overwrite behavior and raise when overwriting is disabled."""

    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output exists and --no-overwrite was set: {path}")
        logging.info("Overwriting existing output: %s", path)


def write_csv(
    df: pd.DataFrame,
    path: Path,
    overwrite: bool,
    index: bool = False,
) -> None:
    """Write a DataFrame to CSV while retaining numerical precision."""

    report_overwrite(path, overwrite)
    df.to_csv(path, index=index, float_format="%.12g")


def write_excel(
    sheets: Mapping[str, pd.DataFrame],
    path: Path,
    overwrite: bool,
) -> None:
    """Write multiple DataFrames to an Excel workbook."""

    report_overwrite(path, overwrite)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe_name = name[:31]
            frame.to_excel(writer, sheet_name=safe_name, index=False)


def save_figure(fig: plt.Figure, stem: str, paths: Mapping[str, Path], dpi: int, overwrite: bool) -> None:
    """Save one figure as PNG, PDF, and SVG."""

    for fmt_key, extension in [
        ("figure_png", ".png"),
        ("figure_pdf", ".pdf"),
        ("figure_svg", ".svg"),
    ]:
        path = paths[fmt_key] / f"{stem}{extension}"
        report_overwrite(path, overwrite)
        kwargs = {"bbox_inches": "tight"}
        if extension == ".png":
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
    plt.close(fig)


def parse_prompt_condition(prompt_type: str) -> tuple[bool, bool, str]:
    """Parse a prompt type into has_name, has_unit, and canonical condition."""

    text = str(prompt_type).strip()
    for prefix in ("en_", "ja_"):
        if text.startswith(prefix):
            suffix = text[len(prefix):]
            break
    else:
        suffix = text

    if suffix not in PROMPT_SUFFIX_TO_CONDITION:
        raise ValueError(
            f"Unrecognized prompt_type '{prompt_type}'. Expected suffixes: "
            f"{sorted(PROMPT_SUFFIX_TO_CONDITION)}"
        )
    condition = PROMPT_SUFFIX_TO_CONDITION[suffix]
    has_name = condition.startswith("with_name")
    has_unit = condition.endswith("with_unit")
    return has_name, has_unit, condition


def normalize_bool(value: object) -> float:
    """Convert common boolean representations to 1.0 or 0.0."""

    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if pd.isna(value):
            return np.nan
        return float(bool(value))
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return 1.0
    if text in {"false", "0", "no", "n"}:
        return 0.0
    return np.nan


def flatten_record(record: dict[str, object]) -> dict[str, object]:
    """Flatten the logprobs object and derive prompt-condition variables."""

    flattened = dict(record)
    logprobs = record.get("logprobs")
    if isinstance(logprobs, Mapping):
        for label in LABEL_ORDER:
            flattened[f"logprob_{label}"] = logprobs.get(label)
    else:
        for label in LABEL_ORDER:
            flattened[f"logprob_{label}"] = np.nan

    prompt_type = record.get("prompt_type")
    try:
        has_name, has_unit, condition = parse_prompt_condition(str(prompt_type))
    except ValueError:
        has_name, has_unit, condition = np.nan, np.nan, np.nan
    flattened["has_name"] = has_name
    flattened["has_unit"] = has_unit
    flattened["condition"] = condition
    return flattened


def iter_jsonl_chunks(
    files: Sequence[Path],
    chunk_size: int,
    diagnostics: Diagnostics,
) -> Iterator[pd.DataFrame]:
    """Yield flattened JSONL records as DataFrame chunks."""

    buffer: list[dict[str, object]] = []
    for path in files:
        logging.info("Reading %s", path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                diagnostics.raw_records += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    diagnostics.invalid_json_records += 1
                    logging.warning(
                        "Invalid JSON skipped: %s line %d (%s)",
                        path,
                        line_number,
                        exc,
                    )
                    continue
                if not isinstance(record, dict):
                    diagnostics.invalid_json_records += 1
                    continue
                buffer.append(flatten_record(record))
                if len(buffer) >= chunk_size:
                    yield pd.DataFrame.from_records(buffer)
                    buffer.clear()
    if buffer:
        yield pd.DataFrame.from_records(buffer)


def validate_columns(columns: Iterable[str]) -> None:
    """Raise a specific error when required input columns are absent."""

    columns_set = set(columns)
    missing = sorted(REQUIRED_COLUMNS - columns_set)
    if missing:
        raise ValueError(
            "Input is missing required columns: "
            + ", ".join(missing)
            + ". Required columns are: "
            + ", ".join(sorted(REQUIRED_COLUMNS))
        )


def preprocess_chunk(chunk: pd.DataFrame, diagnostics: Diagnostics) -> pd.DataFrame:
    """Convert types, derive normalized position, and remove invalid records."""

    validate_columns(chunk.columns)
    chunk = chunk.copy()

    tracked_columns = [
        "model_size",
        "language",
        "prompt_type",
        "item_id",
        "point",
        "reference_min",
        "reference_max",
        "true_label",
        "predicted_label",
        "correct",
        "condition",
    ]
    for column in tracked_columns:
        if column in chunk:
            diagnostics.missing_value_counts[column] = (
                diagnostics.missing_value_counts.get(column, 0)
                + int(chunk[column].isna().sum())
            )

    required_row_columns = [
        "model_size",
        "language",
        "prompt_type",
        "item_id",
        "point",
        "reference_min",
        "reference_max",
        "true_label",
        "predicted_label",
        "correct",
        "condition",
    ]
    missing_required_mask = chunk[required_row_columns].isna().any(axis=1)
    diagnostics.missing_required_records += int(missing_required_mask.sum())
    chunk = chunk.loc[~missing_required_mask].copy()

    chunk["true_label"] = chunk["true_label"].astype(str).str.upper().str.strip()
    chunk["predicted_label"] = chunk["predicted_label"].astype(str).str.upper().str.strip()
    valid_label_mask = (
        chunk["true_label"].isin(LABEL_ORDER)
        & chunk["predicted_label"].isin(LABEL_ORDER)
    )
    diagnostics.invalid_label_records += int((~valid_label_mask).sum())
    chunk = chunk.loc[valid_label_mask].copy()

    numeric_columns = [
        "model_size",
        "point",
        "reference_min",
        "reference_max",
        "logprob_LOW",
        "logprob_IN",
        "logprob_HIGH",
    ]
    for column in numeric_columns:
        chunk[column] = pd.to_numeric(chunk[column], errors="coerce")

    chunk["correct"] = chunk["correct"].map(normalize_bool)
    numeric_required = [
        "model_size",
        "point",
        "reference_min",
        "reference_max",
        "correct",
    ]
    invalid_numeric_mask = chunk[numeric_required].isna().any(axis=1)
    diagnostics.invalid_numeric_records += int(invalid_numeric_mask.sum())
    chunk = chunk.loc[~invalid_numeric_mask].copy()

    width = chunk["reference_max"] - chunk["reference_min"]
    zero_width_mask = (~np.isfinite(width)) | (np.abs(width) < EPS)
    diagnostics.zero_width_reference_records += int(zero_width_mask.sum())
    chunk = chunk.loc[~zero_width_mask].copy()
    width = width.loc[~zero_width_mask]

    chunk["normalized_position"] = (
        chunk["point"] - chunk["reference_min"]
    ) / width
    chunk["language"] = chunk["language"].astype(str).str.lower().str.strip()
    chunk["prompt_type"] = chunk["prompt_type"].astype(str).str.strip()
    chunk["item_id"] = chunk["item_id"].astype(str)
    chunk["condition"] = pd.Categorical(
        chunk["condition"], categories=CONDITION_ORDER, ordered=True
    )
    chunk["true_label"] = pd.Categorical(
        chunk["true_label"], categories=LABEL_ORDER, ordered=True
    )
    chunk["predicted_label"] = pd.Categorical(
        chunk["predicted_label"], categories=LABEL_ORDER, ordered=True
    )
    chunk["has_name"] = chunk["has_name"].astype(bool)
    chunk["has_unit"] = chunk["has_unit"].astype(bool)

    chunk["logprob_LOW_minus_IN"] = chunk["logprob_LOW"] - chunk["logprob_IN"]
    chunk["logprob_IN_minus_HIGH"] = chunk["logprob_IN"] - chunk["logprob_HIGH"]
    chunk["logprob_LOW_minus_HIGH"] = chunk["logprob_LOW"] - chunk["logprob_HIGH"]
    chunk = chunk.loc[
        ~chunk["item_id"].isin(EXCLUDED_ITEM_IDS)
    ].copy()
    return chunk


def load_and_preprocess(
    files: Sequence[Path],
    chunk_size: int,
    diagnostics: Diagnostics,
) -> pd.DataFrame:
    """Load all files in chunks, preprocess them, and remove duplicates."""

    processed_chunks: list[pd.DataFrame] = []
    seen_any = False
    for chunk in iter_jsonl_chunks(files, chunk_size, diagnostics):
        seen_any = True
        processed = preprocess_chunk(chunk, diagnostics)
        if not processed.empty:
            processed_chunks.append(processed)
    if not seen_any:
        raise ValueError("No non-empty JSONL records were found.")
    if not processed_chunks:
        raise ValueError("No valid records remain after preprocessing.")

    df = pd.concat(processed_chunks, ignore_index=True)
    duplicate_subset = [
        "model_size",
        "language",
        "prompt_type",
        "item_id",
        "point",
        "reference_min",
        "reference_max",
        "true_label",
        "predicted_label",
        "correct",
    ]
    duplicate_mask = df.duplicated(subset=duplicate_subset, keep="first")
    diagnostics.duplicate_records = int(duplicate_mask.sum())
    df = df.loc[~duplicate_mask].copy()

    model_order = sorted(df["model_size"].dropna().unique().tolist())
    df["model_size"] = pd.Categorical(
        df["model_size"], categories=model_order, ordered=True
    )
    df["language"] = pd.Categorical(
        df["language"], categories=LANGUAGE_ORDER, ordered=True
    )
    return df.reset_index(drop=True)


def model_values(df: pd.DataFrame) -> list[float]:
    """Return model sizes in natural numeric order."""

    return sorted(float(x) for x in df["model_size"].dropna().astype(float).unique())


def format_model(value: object) -> str:
    """Format model size without unnecessary trailing zeros."""

    number = float(value)
    return f"{number:g}B"


def safe_mean(values: pd.Series | np.ndarray) -> float:
    """Return a finite mean or NaN."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else np.nan


def micro_accuracy(df: pd.DataFrame) -> float:
    """Calculate ordinary record-weighted accuracy."""

    return safe_mean(df["correct"])


def label_macro_accuracy(df: pd.DataFrame) -> float:
    """Calculate the unweighted mean of available true-label accuracies."""

    values = (
        df.groupby("true_label", observed=True)["correct"]
        .mean()
        .reindex(LABEL_ORDER)
        .dropna()
    )
    return safe_mean(values)


def item_macro_accuracy(df: pd.DataFrame) -> float:
    """Calculate the unweighted mean of available item accuracies."""

    values = df.groupby("item_id", observed=True)["correct"].mean()
    return safe_mean(values)


def item_label_macro_accuracy(df: pd.DataFrame) -> float:
    """Calculate mean accuracy across available item × true-label cells."""

    values = df.groupby(["item_id", "true_label"], observed=True)["correct"].mean()
    return safe_mean(values)


def label_accuracy(df: pd.DataFrame, label: str) -> float:
    """Calculate accuracy for one true label."""

    return micro_accuracy(df.loc[df["true_label"].astype(str) == label])


METRIC_FUNCTIONS: dict[str, Callable[[pd.DataFrame], float]] = {
    "micro_accuracy": micro_accuracy,
    "label_macro_accuracy": label_macro_accuracy,
    "item_macro_accuracy": item_macro_accuracy,
    "item_label_macro_accuracy": item_label_macro_accuracy,
}


def percentile_interval(values: Sequence[float], alpha: float = 0.05) -> tuple[float, float]:
    """Calculate a percentile confidence interval, ignoring NaN values."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.nan, np.nan
    return (
        float(np.quantile(array, alpha / 2)),
        float(np.quantile(array, 1 - alpha / 2)),
    )


def cluster_bootstrap_metric(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    n_bootstrap: int,
    rng: np.random.Generator,
    cluster_col: str = "item_id",
) -> tuple[float, float, float]:
    """Estimate a metric and item-cluster bootstrap CI using sufficient statistics.

    This implementation is mathematically equivalent to resampling whole item
    clusters and rebuilding the sampled DataFrame, but avoids repeated pd.concat
    operations over the raw records.
    """

    estimate = metric_fn(df)
    if df.empty:
        return estimate, np.nan, np.nan

    items = pd.Index(df[cluster_col].dropna().unique())
    n_items = len(items)
    if n_items == 0:
        return estimate, np.nan, np.nan

    draws = rng.integers(0, n_items, size=(n_bootstrap, n_items))

    if metric_fn is item_macro_accuracy:
        per_item = (
            df.groupby(cluster_col, observed=True)["correct"]
            .mean()
            .reindex(items)
            .to_numpy(float)
        )
        boot = np.nanmean(per_item[draws], axis=1)

    elif metric_fn is item_label_macro_accuracy:
        cells = (
            df.groupby([cluster_col, "true_label"], observed=True)["correct"]
            .mean()
            .reset_index()
        )
        item_sum = cells.groupby(cluster_col, observed=True)["correct"].sum().reindex(items, fill_value=0).to_numpy(float)
        item_count = cells.groupby(cluster_col, observed=True)["correct"].count().reindex(items, fill_value=0).to_numpy(float)
        numer = item_sum[draws].sum(axis=1)
        denom = item_count[draws].sum(axis=1)
        boot = np.divide(numer, denom, out=np.full(n_bootstrap, np.nan), where=denom > 0)

    elif metric_fn is micro_accuracy:
        grouped = df.groupby(cluster_col, observed=True)["correct"].agg(["sum", "count"]).reindex(items, fill_value=0)
        sums = grouped["sum"].to_numpy(float)
        counts = grouped["count"].to_numpy(float)
        numer = sums[draws].sum(axis=1)
        denom = counts[draws].sum(axis=1)
        boot = np.divide(numer, denom, out=np.full(n_bootstrap, np.nan), where=denom > 0)

    elif metric_fn is label_macro_accuracy:
        grouped = (
            df.groupby([cluster_col, "true_label"], observed=True)["correct"]
            .agg(["sum", "count"])
            .reset_index()
        )
        sum_matrix = np.zeros((n_items, len(LABEL_ORDER)), dtype=float)
        count_matrix = np.zeros((n_items, len(LABEL_ORDER)), dtype=float)
        item_lookup = {item: i for i, item in enumerate(items)}
        label_lookup = {label: i for i, label in enumerate(LABEL_ORDER)}
        for row in grouped.itertuples(index=False):
            item_idx = item_lookup[row[0]]
            label = str(row[1])
            if label in label_lookup:
                label_idx = label_lookup[label]
                sum_matrix[item_idx, label_idx] = float(row[2])
                count_matrix[item_idx, label_idx] = float(row[3])
        sampled_sums = sum_matrix[draws].sum(axis=1)
        sampled_counts = count_matrix[draws].sum(axis=1)
        per_label = np.divide(
            sampled_sums,
            sampled_counts,
            out=np.full_like(sampled_sums, np.nan, dtype=float),
            where=sampled_counts > 0,
        )
        boot = np.nanmean(per_label, axis=1)

    else:
        # Safe fallback for an unrecognized custom metric.
        grouped = {cluster: group for cluster, group in df.groupby(cluster_col, observed=True)}
        boot_values: list[float] = []
        item_array = items.to_numpy()
        for sampled_indices in draws:
            parts = []
            for draw_index, idx in enumerate(sampled_indices):
                part = grouped[item_array[idx]].copy()
                part[cluster_col] = part[cluster_col].astype(str) + f"__bootstrap_{draw_index}"
                parts.append(part)
            boot_values.append(metric_fn(pd.concat(parts, ignore_index=True)))
        boot = np.asarray(boot_values, dtype=float)

    low, high = percentile_interval(boot)
    return estimate, low, high

def paired_record_frames(
    before: pd.DataFrame,
    after: pd.DataFrame,
    key_columns: Sequence[str],
    diagnostics: Diagnostics,
    comparison_name: str,
) -> pd.DataFrame:
    """Create one-to-one paired records and record unmatched counts."""

    before_cols = list(dict.fromkeys(list(key_columns) + ["correct", "item_id"]))
    after_cols = list(dict.fromkeys(list(key_columns) + ["correct", "item_id"]))
    left = before[before_cols].copy()
    right = after[after_cols].copy()

    left["_occurrence"] = left.groupby(list(key_columns), observed=True).cumcount()
    right["_occurrence"] = right.groupby(list(key_columns), observed=True).cumcount()
    merge_keys = list(key_columns) + ["_occurrence"]
    paired = left.merge(
        right,
        on=merge_keys,
        how="inner",
        suffixes=("_before", "_after"),
        validate="one_to_one",
    )
    unmatched = len(left) + len(right) - 2 * len(paired)
    diagnostics.unmatched_pairs[comparison_name] = (
        diagnostics.unmatched_pairs.get(comparison_name, 0) + int(unmatched)
    )
    if "item_id_before" in paired.columns:
        paired["item_id"] = paired["item_id_before"]
    elif "item_id" not in paired.columns and "item_id_after" in paired.columns:
        paired["item_id"] = paired["item_id_after"]
    return paired


def paired_item_label_macro_difference(paired: pd.DataFrame) -> float:
    """Calculate after-minus-before item-and-label macro accuracy difference."""

    if paired.empty:
        return np.nan
    cells = (
        paired.groupby(["item_id", "true_label"], observed=True)[
            ["correct_before", "correct_after"]
        ]
        .mean()
    )
    return safe_mean(cells["correct_after"] - cells["correct_before"])


def paired_effect_within_item(group: pd.DataFrame) -> float:
    """Calculate a paired macro difference within a single item."""

    if group.empty:
        return np.nan
    cells = group.groupby("true_label", observed=True)[
        ["correct_before", "correct_after"]
    ].mean()
    return safe_mean(cells["correct_after"] - cells["correct_before"])


def cluster_bootstrap_paired_difference(
    paired: pd.DataFrame,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Bootstrap a paired item-and-label macro difference by resampling items.

    Uses pre-aggregated item × label differences instead of rebuilding raw
    DataFrames for every bootstrap replicate.
    """

    estimate = paired_item_label_macro_difference(paired)
    if paired.empty:
        return estimate, np.nan, np.nan

    cells = (
        paired.groupby(["item_id", "true_label"], observed=True)[
            ["correct_before", "correct_after"]
        ]
        .mean()
        .reset_index()
    )
    cells["difference"] = cells["correct_after"] - cells["correct_before"]
    items = pd.Index(cells["item_id"].unique())
    n_items = len(items)
    item_sum = cells.groupby("item_id", observed=True)["difference"].sum().reindex(items, fill_value=0).to_numpy(float)
    item_count = cells.groupby("item_id", observed=True)["difference"].count().reindex(items, fill_value=0).to_numpy(float)
    draws = rng.integers(0, n_items, size=(n_bootstrap, n_items))
    numer = item_sum[draws].sum(axis=1)
    denom = item_count[draws].sum(axis=1)
    boot = np.divide(numer, denom, out=np.full(n_bootstrap, np.nan), where=denom > 0)
    low, high = percentile_interval(boot)
    return estimate, low, high

def item_level_sign_flip_test(
    values: pd.Series | np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, str, int]:
    """Two-sided sign-flip test of the mean item-level effect against zero.

    Zero effects are removed because their signs do not affect the statistic.
    For at most 20 non-zero item effects, all sign assignments are enumerated
    exactly. For larger samples, a Monte Carlo sign-flip test is used with the
    +1 correction for an unbiased finite-simulation p-value.
    """

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    array = array[~np.isclose(array, 0.0)]
    n_items = int(array.size)
    if n_items == 0:
        return 1.0, "exact sign-flip permutation", 0

    observed = abs(float(array.mean()))
    tolerance = 1e-15

    if n_items <= 20:
        n_assignments = 1 << n_items
        extreme = 0
        exact_batch = 65_536
        bit_positions = np.arange(n_items, dtype=np.uint64)
        for start in range(0, n_assignments, exact_batch):
            stop = min(start + exact_batch, n_assignments)
            indices = np.arange(start, stop, dtype=np.uint64)[:, None]
            bits = (indices >> bit_positions) & 1
            signs = 2.0 * bits.astype(float) - 1.0
            permuted = np.abs((signs * array).mean(axis=1))
            extreme += int(np.count_nonzero(permuted >= observed - tolerance))
        p_value = extreme / n_assignments
        return float(p_value), "exact sign-flip permutation", n_assignments

    extreme = 0
    batch_size = min(10_000, n_permutations)
    completed = 0
    while completed < n_permutations:
        batch = min(batch_size, n_permutations - completed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(batch, n_items))
        permuted = np.abs((signs * array).mean(axis=1))
        extreme += int(np.count_nonzero(permuted >= observed - tolerance))
        completed += batch
    p_value = (extreme + 1.0) / (n_permutations + 1.0)
    return float(p_value), "Monte Carlo sign-flip permutation", n_permutations


def paired_effect_pvalue(
    paired: pd.DataFrame,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, str, int, int]:
    """Test paired effects using laboratory item as the inferential unit."""

    if paired.empty:
        return np.nan, "sign-flip permutation", 0, 0
    item_effects = (
        paired.groupby("item_id", observed=True)
        .apply(paired_effect_within_item, include_groups=False)
        .dropna()
    )
    p_value, method, permutations_used = item_level_sign_flip_test(
        item_effects, n_permutations, rng
    )
    return p_value, method, int(len(item_effects)), permutations_used


def holm_adjust(frame: pd.DataFrame, family_columns: Sequence[str]) -> pd.DataFrame:
    """Add Holm-adjusted p-values within explicitly defined families."""

    result = frame.copy()
    result["p_value_holm"] = np.nan
    if result.empty or "p_value_raw" not in result:
        return result
    groupby_key: str | list[str]
    if len(family_columns) == 1:
        groupby_key = family_columns[0]
    else:
        groupby_key = list(family_columns)
    grouped = result.groupby(groupby_key, dropna=False, observed=True)
    for _, indices in grouped.groups.items():
        idx = list(indices)
        valid_idx = [i for i in idx if pd.notna(result.at[i, "p_value_raw"])]
        if not valid_idx:
            continue
        raw = result.loc[valid_idx, "p_value_raw"].astype(float).to_numpy()
        order = np.argsort(raw)
        adjusted = np.minimum(1.0, np.maximum.accumulate(
            raw[order] * np.arange(len(raw), 0, -1)
        ))
        result.loc[[valid_idx[i] for i in order], "p_value_holm"] = adjusted
    return result


def metric_summary(
    df: pd.DataFrame,
    metric_name: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float]:
    """Return estimate and cluster-bootstrap interval for a named metric."""

    rng = np.random.default_rng(seed)
    estimate, low, high = cluster_bootstrap_metric(
        df, METRIC_FUNCTIONS[metric_name], n_bootstrap, rng
    )
    return {"estimate": estimate, "ci_low": low, "ci_high": high}


def table1_overall_performance(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Create Table 1 with model and overall performance."""

    rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame]] = [
        (format_model(model), df.loc[df["model_size"].astype(float) == model])
        for model in models
    ]
    subsets.append(("Overall", df))

    for row_index, (label, subset) in enumerate(subsets):
        row: dict[str, object] = {"model": label, "n_records": len(subset)}
        for metric_index, metric_name in enumerate(
            ["label_macro_accuracy", "item_macro_accuracy", "item_label_macro_accuracy"]
        ):
            summary = metric_summary(
                subset,
                metric_name,
                n_bootstrap,
                seed + row_index * 100 + metric_index,
            )
            row[metric_name] = summary["estimate"]
            row[f"{metric_name}_ci_low"] = summary["ci_low"]
            row[f"{metric_name}_ci_high"] = summary["ci_high"]
        for label_index, true_label in enumerate(LABEL_ORDER):
            label_subset = subset.loc[subset["true_label"].astype(str) == true_label]
            summary = metric_summary(
                label_subset,
                "item_macro_accuracy",
                n_bootstrap,
                seed + row_index * 100 + 20 + label_index,
            )
            key = f"{true_label.lower()}_accuracy"
            row[key] = summary["estimate"]
            row[f"{key}_ci_low"] = summary["ci_low"]
            row[f"{key}_ci_high"] = summary["ci_high"]
        rows.append(row)
    result = pd.DataFrame(rows)
    result.insert(
        1,
        "accuracy_definition",
        "Primary: mean of available item_id × true_label accuracies; "
        "label-specific: mean of available item_id accuracies",
    )
    return result


def language_comparison_statistics(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
    diagnostics: Diagnostics,
) -> pd.DataFrame:
    """Calculate paired JA-minus-EN effects by model and condition."""

    rows: list[dict[str, object]] = []
    # Inferential language comparisons are model-specific.
    # "Overall" below refers only to pooling the four information conditions
    # within each model; model sizes are never pooled for hypothesis testing.
    model_groups: list[tuple[str, pd.DataFrame]] = [
        (format_model(model), df.loc[df["model_size"].astype(float) == model])
        for model in models
    ]

    conditions: list[str | None] = CONDITION_ORDER + [None]
    counter = 0
    for model_label, model_df in model_groups:
        for condition in conditions:
            subset = model_df if condition is None else model_df.loc[
                model_df["condition"].astype(str) == condition
            ]
            en = subset.loc[subset["language"].astype(str) == "en"]
            ja = subset.loc[subset["language"].astype(str) == "ja"]
            key_columns = ["model_size", "condition", "item_id", "reference_min", "reference_max", "point", "true_label"]
            if condition is None:
                key_columns.append("prompt_type")
                en = en.assign(
                    prompt_type=en["prompt_type"].astype(str).str.replace(r"^en_", "", regex=True)
                )
                ja = ja.assign(
                    prompt_type=ja["prompt_type"].astype(str).str.replace(r"^ja_", "", regex=True)
                )
            paired = paired_record_frames(
                en,
                ja,
                key_columns,
                diagnostics,
                f"language:{model_label}:{condition or 'overall'}",
            )
            effect, low, high = cluster_bootstrap_paired_difference(
                paired, n_bootstrap, np.random.default_rng(seed + counter)
            )
            p_value, test_method, n_test_items, permutations_used = paired_effect_pvalue(
                paired, n_permutations, np.random.default_rng(seed + 1_000_000 + counter)
            )
            rows.append(
                {
                    "model": model_label,
                    "condition": condition or "Overall",
                    "en_accuracy": item_label_macro_accuracy(en),
                    "ja_accuracy": item_label_macro_accuracy(ja),
                    "difference": effect,
                    "difference_pp": 100 * effect if pd.notna(effect) else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                    "ci_low_pp": 100 * low if pd.notna(low) else np.nan,
                    "ci_high_pp": 100 * high if pd.notna(high) else np.nan,
                    "p_value_raw": p_value,
                    "test_method": test_method,
                    "n_test_items": n_test_items,
                    "permutations_used": permutations_used,
                    "n_pairs": len(paired),
                }
            )
            counter += 1
    result = pd.DataFrame(rows)
    result["family"] = result["condition"].map(
        lambda x: "model_language_effect_overall" if x == "Overall"
        else "model_language_effect_by_condition"
    )
    return holm_adjust(result, ["family"])


def table2_language_performance(
    language_stats: pd.DataFrame,
    models: Sequence[float],
) -> pd.DataFrame:
    """Pivot language statistics into Table 2 format."""

    model_order = [format_model(m) for m in models]
    condition_order = CONDITION_ORDER + ["Overall"]
    rows: list[dict[str, object]] = []
    for model in model_order:
        row: dict[str, object] = {
            "model": model,
            "accuracy_definition": "Item-and-label macro accuracy",
        }
        for condition in condition_order:
            match = language_stats.loc[
                (language_stats["model"] == model)
                & (language_stats["condition"] == condition)
            ]
            prefix = (
                "overall" if condition == "Overall" else condition
            )
            if match.empty:
                row[f"{prefix}_en"] = np.nan
                row[f"{prefix}_ja"] = np.nan
                row[f"{prefix}_delta_ja_minus_en"] = np.nan
            else:
                record = match.iloc[0]
                row[f"{prefix}_en"] = record["en_accuracy"]
                row[f"{prefix}_ja"] = record["ja_accuracy"]
                row[f"{prefix}_delta_ja_minus_en"] = record["difference"]
        rows.append(row)
    return pd.DataFrame(rows)


def table3_label_language_difference(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
    diagnostics: Diagnostics,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create Table 3 and its detailed paired statistics."""

    # Holm correction is applied across model-specific tests only.
    # The label value "Overall" remains as the label-pooled outcome within
    # each model, but there is no additional group pooling model sizes.
    model_groups: list[tuple[str, pd.DataFrame]] = [
        (format_model(model), df.loc[df["model_size"].astype(float) == model])
        for model in models
    ]
    detailed_rows: list[dict[str, object]] = []
    counter = 0

    for model_label, subset in model_groups:
        for label in LABEL_ORDER + ["Overall"]:
            label_df = subset if label == "Overall" else subset.loc[
                subset["true_label"].astype(str) == label
            ]
            en = label_df.loc[label_df["language"].astype(str) == "en"].copy()
            ja = label_df.loc[label_df["language"].astype(str) == "ja"].copy()
            en["prompt_suffix"] = en["prompt_type"].astype(str).str.replace(
                r"^en_", "", regex=True
            )
            ja["prompt_suffix"] = ja["prompt_type"].astype(str).str.replace(
                r"^ja_", "", regex=True
            )
            paired = paired_record_frames(
                en,
                ja,
                ["model_size", "prompt_suffix", "item_id", "reference_min", "reference_max", "point", "true_label"],
                diagnostics,
                f"label_language:{model_label}:{label}",
            )
            effect, low, high = cluster_bootstrap_paired_difference(
                paired, n_bootstrap, np.random.default_rng(seed + counter)
            )
            p_value, test_method, n_test_items, permutations_used = paired_effect_pvalue(
                paired, n_permutations, np.random.default_rng(seed + 1_000_000 + counter)
            )
            detailed_rows.append(
                {
                    "model": model_label,
                    "label": label,
                    "en_accuracy": item_label_macro_accuracy(en),
                    "ja_accuracy": item_label_macro_accuracy(ja),
                    "difference": effect,
                    "difference_pp": 100 * effect if pd.notna(effect) else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                    "p_value_raw": p_value,
                    "test_method": test_method,
                    "n_test_items": n_test_items,
                    "permutations_used": permutations_used,
                    "n_pairs": len(paired),
                    "family": "model_label_language_effect",
                }
            )
            counter += 1

    stats_df = holm_adjust(pd.DataFrame(detailed_rows), ["family"])
    rows: list[dict[str, object]] = []
    for model_label, _ in model_groups:
        row: dict[str, object] = {
            "model": model_label,
            "accuracy_definition": "Item-and-label macro accuracy",
        }
        for label in LABEL_ORDER + ["Overall"]:
            match = stats_df.loc[
                (stats_df["model"] == model_label) & (stats_df["label"] == label)
            ].iloc[0]
            key = label.lower()
            row[f"{key}_en"] = match["en_accuracy"]
            row[f"{key}_ja"] = match["ja_accuracy"]
            row[f"{key}_delta"] = match["difference"]
        rows.append(row)
    return pd.DataFrame(rows), stats_df


def condition_accuracy(
    df: pd.DataFrame,
    has_name: bool,
    has_unit: bool,
) -> float:
    """Calculate primary accuracy for one 2×2 prompt condition."""

    subset = df.loc[
        (df["has_name"] == has_name) & (df["has_unit"] == has_unit)
    ]
    return item_label_macro_accuracy(subset)


def factorial_effects(df: pd.DataFrame) -> dict[str, float]:
    """Calculate 2×2 condition accuracies and marginal effects."""

    a00 = condition_accuracy(df, False, False)
    a01 = condition_accuracy(df, False, True)
    a10 = condition_accuracy(df, True, False)
    a11 = condition_accuracy(df, True, True)
    unit_effect = safe_mean([a01 - a00, a11 - a10])
    name_effect = safe_mean([a10 - a00, a11 - a01])
    interaction = (a11 - a10) - (a01 - a00)
    return {
        "no_name_no_unit": a00,
        "no_name_with_unit": a01,
        "with_name_no_unit": a10,
        "with_name_with_unit": a11,
        "unit_effect": unit_effect,
        "name_effect": name_effect,
        "interaction_effect": interaction,
    }


def bootstrap_factorial_effect(
    df: pd.DataFrame,
    effect_name: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Bootstrap one factorial effect by item clusters using cell summaries."""

    estimate = factorial_effects(df)[effect_name]
    if df.empty:
        return estimate, np.nan, np.nan

    cells = (
        df.groupby(["item_id", "true_label", "condition"], observed=True)["correct"]
        .mean()
        .reset_index()
    )
    items = pd.Index(cells["item_id"].unique())
    n_items = len(items)
    if n_items == 0:
        return estimate, np.nan, np.nan

    sums = np.zeros((n_items, len(CONDITION_ORDER)), dtype=float)
    counts = np.zeros((n_items, len(CONDITION_ORDER)), dtype=float)
    item_lookup = {item: i for i, item in enumerate(items)}
    condition_lookup = {condition: i for i, condition in enumerate(CONDITION_ORDER)}
    for row in cells.itertuples(index=False):
        condition = str(row.condition)
        if condition not in condition_lookup:
            continue
        i = item_lookup[row.item_id]
        j = condition_lookup[condition]
        sums[i, j] += float(row.correct)
        counts[i, j] += 1.0

    draws = rng.integers(0, n_items, size=(n_bootstrap, n_items))
    sampled_sums = sums[draws].sum(axis=1)
    sampled_counts = counts[draws].sum(axis=1)
    acc = np.divide(
        sampled_sums,
        sampled_counts,
        out=np.full_like(sampled_sums, np.nan, dtype=float),
        where=sampled_counts > 0,
    )
    a00, a01, a10, a11 = (acc[:, i] for i in range(4))
    if effect_name == "unit_effect":
        boot = np.nanmean(np.column_stack([a01 - a00, a11 - a10]), axis=1)
    elif effect_name == "name_effect":
        boot = np.nanmean(np.column_stack([a10 - a00, a11 - a01]), axis=1)
    elif effect_name == "interaction_effect":
        boot = (a11 - a10) - (a01 - a00)
    else:
        raise ValueError(f"Unknown factorial effect: {effect_name}")

    low, high = percentile_interval(boot)
    return estimate, low, high

def build_condition_pair(
    df: pd.DataFrame,
    before_name: bool,
    before_unit: bool,
    after_name: bool,
    after_unit: bool,
    diagnostics: Diagnostics,
    comparison_name: str,
) -> pd.DataFrame:
    """Pair records from two prompt conditions."""

    before = df.loc[
        (df["has_name"] == before_name) & (df["has_unit"] == before_unit)
    ]
    after = df.loc[
        (df["has_name"] == after_name) & (df["has_unit"] == after_unit)
    ]
    return paired_record_frames(
        before,
        after,
        ["model_size", "language", "item_id", "reference_min", "reference_max", "point", "true_label"],
        diagnostics,
        comparison_name,
    )


def average_two_paired_effects(
    pair1: pd.DataFrame,
    pair2: pd.DataFrame,
) -> tuple[float, pd.Series]:
    """Calculate a marginal effect as the equal mean of two paired contrasts."""

    effects: list[float] = []
    item_series: list[pd.Series] = []
    for paired in (pair1, pair2):
        effect = paired_item_label_macro_difference(paired)
        effects.append(effect)
        if not paired.empty:
            series = paired.groupby("item_id", observed=True).apply(
                paired_effect_within_item, include_groups=False
            )
            item_series.append(series)
    combined = pd.concat(item_series, axis=1).mean(axis=1) if item_series else pd.Series(dtype=float)
    return safe_mean(effects), combined.dropna()


def paired_factorial_pvalues(
    df: pd.DataFrame,
    diagnostics: Diagnostics,
    prefix: str,
    n_permutations: int,
    seed: int,
) -> dict[str, dict[str, object]]:
    """Test unit, name, and interaction effects at the laboratory-item level."""

    unit0 = build_condition_pair(
        df, False, False, False, True, diagnostics, f"{prefix}:unit_no_name"
    )
    unit1 = build_condition_pair(
        df, True, False, True, True, diagnostics, f"{prefix}:unit_with_name"
    )
    name0 = build_condition_pair(
        df, False, False, True, False, diagnostics, f"{prefix}:name_no_unit"
    )
    name1 = build_condition_pair(
        df, False, True, True, True, diagnostics, f"{prefix}:name_with_unit"
    )

    _, unit_items = average_two_paired_effects(unit0, unit1)
    _, name_items = average_two_paired_effects(name0, name1)

    interaction_items = pd.concat(
        [
            unit1.groupby("item_id", observed=True).apply(
                paired_effect_within_item, include_groups=False
            ).rename("with_name"),
            unit0.groupby("item_id", observed=True).apply(
                paired_effect_within_item, include_groups=False
            ).rename("no_name"),
        ],
        axis=1,
    ).dropna()
    interaction_values = interaction_items["with_name"] - interaction_items["no_name"]

    results: dict[str, dict[str, object]] = {}
    for index, (effect_name, values) in enumerate(
        [
            ("unit_effect", unit_items),
            ("name_effect", name_items),
            ("interaction_effect", interaction_values),
        ]
    ):
        p_value, method, permutations_used = item_level_sign_flip_test(
            values, n_permutations, np.random.default_rng(seed + index)
        )
        results[effect_name] = {
            "p_value": p_value,
            "test_method": method,
            "n_test_items": int(pd.Series(values).dropna().shape[0]),
            "permutations_used": permutations_used,
        }
    return results


def table4_factorial_effects(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
    diagnostics: Diagnostics,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create Table 4 and model-level factorial-effect statistics."""

    # Factorial-effect hypothesis tests are model-specific; model sizes are
    # not pooled into an additional Overall group.
    groups: list[tuple[str, pd.DataFrame]] = [
        (format_model(model), df.loc[df["model_size"].astype(float) == model])
        for model in models
    ]
    rows: list[dict[str, object]] = []
    stats_rows: list[dict[str, object]] = []
    counter = 0
    for model_label, subset in groups:
        effects = factorial_effects(subset)
        row: dict[str, object] = {
            "model": model_label,
            "accuracy_definition": "Item-and-label macro accuracy",
            **{condition: effects[condition] for condition in CONDITION_ORDER},
            "unit_mean_effect_pp": 100 * effects["unit_effect"],
            "item_name_mean_effect_pp": 100 * effects["name_effect"],
            "interaction_effect_pp": 100 * effects["interaction_effect"],
            "interaction_definition": "(with_name_unit - with_name_no_unit) - "
            "(no_name_with_unit - no_name_no_unit)",
        }
        rows.append(row)

        pvalues = paired_factorial_pvalues(
            subset, diagnostics, f"factorial:{model_label}",
            n_permutations, seed + 1_000_000 + counter * 10,
        )
        for effect_name in ["unit_effect", "name_effect", "interaction_effect"]:
            estimate, low, high = bootstrap_factorial_effect(
                subset,
                effect_name,
                n_bootstrap,
                np.random.default_rng(seed + counter),
            )
            stats_rows.append(
                {
                    "model": model_label,
                    "effect": effect_name,
                    "estimate": estimate,
                    "estimate_pp": 100 * estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "ci_low_pp": 100 * low,
                    "ci_high_pp": 100 * high,
                    "p_value_raw": pvalues[effect_name]["p_value"],
                    "test_method": pvalues[effect_name]["test_method"],
                    "n_test_items": pvalues[effect_name]["n_test_items"],
                    "permutations_used": pvalues[effect_name]["permutations_used"],
                    "family": f"model_{effect_name}",
                }
            )
            counter += 1
    stats_df = holm_adjust(pd.DataFrame(stats_rows), ["family"])
    return pd.DataFrame(rows), stats_df


def bootstrap_item_effect(
    item_df: pd.DataFrame,
    effect_name: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Bootstrap an item-specific effect while preserving paired conditions.

    For descriptive item-level intervals, the resampling unit is a matched
    measurement within each true-label stratum. The four prompt conditions are
    kept together during resampling, so the paired design is preserved. Label
    strata are then equally weighted, matching the item-and-label macro accuracy
    definition.
    """

    estimate = factorial_effects(item_df)[effect_name]
    keys = [
        "model_size",
        "language",
        "reference_min",
        "reference_max",
        "point",
        "true_label",
    ]
    paired = (
        item_df.groupby(keys + ["condition"], observed=True)["correct"]
        .mean()
        .unstack("condition")
        .reindex(columns=CONDITION_ORDER)
        .dropna(how="any")
        .reset_index()
    )
    if paired.empty:
        return estimate, np.nan, np.nan

    label_boot: list[np.ndarray] = []
    for label in LABEL_ORDER:
        label_rows = paired.loc[paired["true_label"].astype(str) == label, CONDITION_ORDER]
        matrix = label_rows.to_numpy(dtype=float)
        n_rows = matrix.shape[0]
        if n_rows == 0:
            continue
        draws = rng.integers(0, n_rows, size=(n_bootstrap, n_rows))
        sampled_condition_means = matrix[draws].mean(axis=1)
        label_boot.append(sampled_condition_means)

    if not label_boot:
        return estimate, np.nan, np.nan

    # Shape: bootstrap replicate × available label × four conditions.
    acc = np.stack(label_boot, axis=1).mean(axis=1)
    a00, a01, a10, a11 = (acc[:, i] for i in range(4))
    if effect_name == "unit_effect":
        boot = np.mean(np.column_stack([a01 - a00, a11 - a10]), axis=1)
    elif effect_name == "name_effect":
        boot = np.mean(np.column_stack([a10 - a00, a11 - a01]), axis=1)
    elif effect_name == "interaction_effect":
        boot = (a11 - a10) - (a01 - a00)
    else:
        raise ValueError(f"Unknown factorial effect: {effect_name}")

    low, high = percentile_interval(boot)
    return estimate, low, high


def table5_item_effects(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Create descriptive item-level condition effects with bootstrap CIs only.

    Individual laboratory items are treated as an exploratory/descriptive
    analysis. No item-specific hypothesis tests or multiplicity adjustments
    are performed.
    """

    rows: list[dict[str, object]] = []
    counter = 0

    for model in models:
        model_df = df.loc[df["model_size"].astype(float) == model]
        for item_id, item_df in model_df.groupby("item_id", observed=True, sort=True):
            display_names = item_df["item_display_name"].dropna().unique()
            item_display_name = (
                str(display_names[0])
                if len(display_names)
                else str(item_id)
            )

            effects = factorial_effects(item_df)
            counts = item_df["true_label"].astype(str).value_counts()
            base = {
                "model": format_model(model),
                "model_size": model,
                "item_id": item_id,
                "item_display_name": item_display_name,
                "overall_accuracy": item_label_macro_accuracy(item_df),
                **{condition: effects[condition] for condition in CONDITION_ORDER},
                "n_records": len(item_df),
                "n_LOW": int(counts.get("LOW", 0)),
                "n_IN": int(counts.get("IN", 0)),
                "n_HIGH": int(counts.get("HIGH", 0)),
            }

            for effect_name in ["unit_effect", "name_effect", "interaction_effect"]:
                estimate, low, high = bootstrap_item_effect(
                    item_df,
                    effect_name,
                    n_bootstrap,
                    np.random.default_rng(seed + counter),
                )
                rows.append(
                    {
                        **base,
                        "effect": effect_name,
                        "effect_estimate": estimate,
                        "effect_estimate_pp": 100 * estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "ci_low_pp": 100 * low,
                        "ci_high_pp": 100 * high,
                        "accuracy_definition": "Item-and-label macro accuracy",
                        "analysis_role": "Exploratory descriptive item-level analysis",
                        "interaction_definition": "(with_name_unit - with_name_no_unit) - "
                        "(no_name_with_unit - no_name_no_unit)",
                    }
                )
                counter += 1

    return pd.DataFrame(rows)


def build_bin_edges(minimum: float, maximum: float, n_bins: int) -> np.ndarray:
    """Create shared normalized-position bin edges."""

    return np.linspace(minimum, maximum, n_bins + 1)


def assign_position_bins(df: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    """Assign normalized positions to shared interval bins."""

    result = df.copy()
    result["position_bin"] = pd.cut(
        result["normalized_position"],
        bins=edges,
        include_lowest=True,
        right=True,
        labels=False,
    )
    centers = (edges[:-1] + edges[1:]) / 2
    result["bin_center"] = result["position_bin"].map(
        lambda value: centers[int(value)] if pd.notna(value) else np.nan
    )
    return result


def bin_accuracy_summary(
    df: pd.DataFrame,
    group_columns: Sequence[str],
    n_bootstrap: int,
    seed: int,
    min_items_per_bin: int,
) -> pd.DataFrame:
    """Aggregate binned item-and-label macro accuracy and item-bootstrap intervals."""

    rows: list[dict[str, object]] = []
    counter = 0
    valid = df.loc[df["position_bin"].notna()].copy()
    for keys, group in valid.groupby(list(group_columns) + ["position_bin"], observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(zip(list(group_columns) + ["position_bin"], keys))
        item_count = group["item_id"].nunique()
        record_count = len(group)
        estimate, low, high = cluster_bootstrap_metric(
            group,
            item_label_macro_accuracy,
            n_bootstrap,
            np.random.default_rng(seed + counter),
        )
        rows.append(
            {
                **key_values,
                "bin_center": safe_mean(group["bin_center"]),
                "accuracy": estimate,
                "ci_low": low,
                "ci_high": high,
                "n_items": item_count,
                "n_records": record_count,
                "plot_eligible": item_count >= min_items_per_bin,
                "accuracy_definition": "Mean of item_id × true_label accuracies within bin",
            }
        )
        counter += 1
    return pd.DataFrame(rows)


def bin_logprob_summary(
    df: pd.DataFrame,
    group_columns: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Aggregate binned log-probability differences with item-macro means."""

    diff_columns = {
        "LOW_minus_IN": "logprob_LOW_minus_IN",
        "IN_minus_HIGH": "logprob_IN_minus_HIGH",
        "LOW_minus_HIGH": "logprob_LOW_minus_HIGH",
    }
    rows: list[dict[str, object]] = []
    counter = 0
    valid = df.loc[df["position_bin"].notna()].copy()
    grouped_bins = valid.groupby(list(group_columns) + ["position_bin"], observed=True)
    total_groups = grouped_bins.ngroups
    for group_index, (keys, group) in enumerate(grouped_bins, start=1):
        if group_index == 1 or group_index % 100 == 0 or group_index == total_groups:
            logging.info(
                "Figure 4 aggregation: bin-group %d/%d", group_index, total_groups
            )
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(zip(list(group_columns) + ["position_bin"], keys))
        for difference_name, column in diff_columns.items():
            usable = group.loc[group[column].notna()].copy()
            item_means = usable.groupby("item_id", observed=True)[column].mean()
            estimate = safe_mean(item_means)
            values = item_means.to_numpy(dtype=float)
            rng = np.random.default_rng(seed + counter)
            if values.size:
                # Vectorized item-cluster bootstrap. Each row is one bootstrap
                # sample containing the same number of item draws as the
                # observed number of contributing items. This is equivalent to
                # the former Python loop with rng.choice(..., replace=True),
                # but performs all bootstrap replicates in NumPy at once.
                draw_indices = rng.integers(
                    0, values.size, size=(n_bootstrap, values.size)
                )
                boot_values = values[draw_indices].mean(axis=1)
            else:
                boot_values = np.empty(0, dtype=float)
            low, high = percentile_interval(boot_values)
            rows.append(
                {
                    **key_values,
                    "bin_center": safe_mean(group["bin_center"]),
                    "difference_type": difference_name,
                    "mean_logprob_difference": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n_items": int(usable["item_id"].nunique()),
                    "n_records": len(usable),
                    "aggregation": "Mean within item, then unweighted mean across items",
                }
            )
            counter += 1
    return pd.DataFrame(rows)


def estimate_zero_crossings(
    summary: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Estimate first zero crossing by linear interpolation for two adjacent contrasts."""

    target_differences = ["LOW_minus_IN", "IN_minus_HIGH"]
    rows: list[dict[str, object]] = []
    for keys, group in summary.loc[
        summary["difference_type"].isin(target_differences)
    ].groupby(list(group_columns) + ["difference_type"], observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(
            zip(list(group_columns) + ["difference_type"], keys)
        )
        ordered = group.sort_values("bin_center")
        x = ordered["bin_center"].to_numpy(float)
        y = ordered["mean_logprob_difference"].to_numpy(float)
        crossing = np.nan
        left_x = right_x = left_y = right_y = np.nan
        for index in range(len(x) - 1):
            if not np.isfinite(y[index]) or not np.isfinite(y[index + 1]):
                continue
            if y[index] == 0:
                crossing = x[index]
                left_x = right_x = x[index]
                left_y = right_y = y[index]
                break
            if y[index] * y[index + 1] < 0:
                left_x, right_x = x[index], x[index + 1]
                left_y, right_y = y[index], y[index + 1]
                crossing = left_x + (0 - left_y) * (right_x - left_x) / (right_y - left_y)
                break
        rows.append(
            {
                **key_values,
                "estimated_zero_crossing": crossing,
                "left_bin_center": left_x,
                "right_bin_center": right_x,
                "left_value": left_y,
                "right_value": right_y,
                "method": "Linear interpolation between adjacent bin centers",
            }
        )
    return pd.DataFrame(rows)


def set_publication_defaults() -> None:
    """Set restrained publication-oriented matplotlib defaults."""

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def panel_grid(n_panels: int, max_columns: int = 3) -> tuple[int, int]:
    """Return a compact panel-grid shape."""

    columns = min(max_columns, max(1, n_panels))
    rows = math.ceil(n_panels / columns)
    return rows, columns


def figure2_data(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Aggregate Figure 2 model, language, and condition values."""

    rows: list[dict[str, object]] = []
    counter = 0
    for model in models:
        for language in LANGUAGE_ORDER:
            for condition in CONDITION_ORDER:
                subset = df.loc[
                    (df["model_size"].astype(float) == model)
                    & (df["language"].astype(str) == language)
                    & (df["condition"].astype(str) == condition)
                ]
                estimate, low, high = cluster_bootstrap_metric(
                    subset,
                    item_label_macro_accuracy,
                    n_bootstrap,
                    np.random.default_rng(seed + counter),
                )
                rows.append(
                    {
                        "model_size": model,
                        "model": format_model(model),
                        "language": language,
                        "condition": condition,
                        "accuracy": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "n_items": subset["item_id"].nunique(),
                        "n_records": len(subset),
                    }
                )
                counter += 1
    return pd.DataFrame(rows)


def plot_figure2(data: pd.DataFrame, paths: Mapping[str, Path], dpi: int, overwrite: bool) -> None:
    """Plot Figure 2: overall performance by model and prompt condition."""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    markers = ["o", "s", "^", "D"]
    for axis, language in zip(axes, LANGUAGE_ORDER):
        subset = data.loc[data["language"] == language]
        for marker, condition in zip(markers, CONDITION_ORDER):
            series = subset.loc[subset["condition"] == condition].sort_values("model_size")
            axis.errorbar(
                series["model_size"],
                series["accuracy"],
                yerr=[
                    np.maximum(0, series["accuracy"] - series["ci_low"]),
                    np.maximum(0, series["ci_high"] - series["accuracy"]),
                ],
                marker=marker,
                linewidth=1.2,
                capsize=2.5,
                label=CONDITION_LABELS[condition],
            )
        axis.set_title("English" if language == "en" else "Japanese")
        axis.set_xlabel("Model size (B parameters)")
        axis.set_ylim(0, 1)
        axis.set_xticks(sorted(data["model_size"].unique()))
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Item-and-label macro accuracy")
    axes[1].legend(frameon=False, loc="best")
    fig.tight_layout()
    save_figure(fig, "figure2_model_overall_performance", paths, dpi, overwrite)


def plot_figure3(
    data: pd.DataFrame,
    series_mode: str,
    models: Sequence[float],
    paths: Mapping[str, Path],
    dpi: int,
    overwrite: bool,
) -> None:
    """Plot Figure 3: binned normalized-position accuracy."""

    rows, columns = panel_grid(len(models))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.2 * columns, 3.2 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    series_column = "language" if series_mode == "language" else "condition"
    series_values = LANGUAGE_ORDER if series_mode == "language" else CONDITION_ORDER
    markers = ["o", "s", "^", "D"]
    for axis, model in zip(axes.ravel(), models):
        panel = data.loc[
            (data["model_size"].astype(float) == model) & data["plot_eligible"]
        ]
        for marker, series_value in zip(markers, series_values):
            series = panel.loc[panel[series_column].astype(str) == series_value].sort_values(
                "bin_center"
            )
            if series.empty:
                continue
            label = (
                {"en": "English", "ja": "Japanese"}[series_value]
                if series_mode == "language"
                else CONDITION_LABELS[series_value]
            )
            axis.plot(
                series["bin_center"],
                series["accuracy"],
                marker=marker,
                markersize=3,
                linewidth=0.9,
                label=label,
            )
            axis.fill_between(
                series["bin_center"].to_numpy(float),
                series["ci_low"].to_numpy(float),
                series["ci_high"].to_numpy(float),
                alpha=0.15,
            )
        axis.axvline(0, linestyle="--", linewidth=0.8)
        axis.axvline(1, linestyle="--", linewidth=0.8)
        axis.set_title(format_model(model))
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.2)
    for axis in axes[-1, :]:
        axis.set_xlabel("Normalized position")
    for axis in axes[:, 0]:
        axis.set_ylabel("Item-and-label macro accuracy")
    for axis in axes.ravel()[len(models):]:
        axis.set_visible(False)
    axes.ravel()[min(len(models), len(axes.ravel())) - 1].legend(
        frameon=False, fontsize=7
    )
    fig.tight_layout()
    save_figure(
        fig,
        f"figure3_accuracy_by_normalized_position_{series_mode}",
        paths,
        dpi,
        overwrite,
    )


def plot_figure4(
    data: pd.DataFrame,
    group_mode: str,
    models: Sequence[float],
    paths: Mapping[str, Path],
    dpi: int,
    overwrite: bool,
) -> None:
    """Plot Figure 4 for each language or condition grouping value."""

    group_column = "language" if group_mode == "language" else "condition"
    group_values = LANGUAGE_ORDER if group_mode == "language" else CONDITION_ORDER
    line_styles = ["-", "--", "-."]
    diff_labels = {
        "LOW_minus_IN": "LOW − IN",
        "IN_minus_HIGH": "IN − HIGH",
        "LOW_minus_HIGH": "LOW − HIGH",
    }
    for group_value in group_values:
        rows, columns = panel_grid(len(models))
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(4.2 * columns, 3.2 * rows),
            sharex=True,
            squeeze=False,
        )
        for axis, model in zip(axes.ravel(), models):
            panel = data.loc[
                (data["model_size"].astype(float) == model)
                & (data[group_column].astype(str) == group_value)
            ]
            for linestyle, difference_type in zip(line_styles, diff_labels):
                series = panel.loc[
                    panel["difference_type"] == difference_type
                ].sort_values("bin_center")
                if series.empty:
                    continue
                axis.plot(
                    series["bin_center"],
                    series["mean_logprob_difference"],
                    linestyle=linestyle,
                    marker="o",
                    markersize=2.5,
                    linewidth=1.0,
                    label=diff_labels[difference_type],
                )
                axis.fill_between(
                    series["bin_center"].to_numpy(float),
                    series["ci_low"].to_numpy(float),
                    series["ci_high"].to_numpy(float),
                    alpha=0.12,
                )
            axis.axhline(0, linewidth=0.8)
            axis.axvline(0, linestyle="--", linewidth=0.8)
            axis.axvline(1, linestyle="--", linewidth=0.8)
            axis.set_title(format_model(model))
            axis.grid(axis="y", alpha=0.2)
        for axis in axes[-1, :]:
            axis.set_xlabel("Normalized position")
        for axis in axes[:, 0]:
            axis.set_ylabel("Log probability difference")
        for axis in axes.ravel()[len(models):]:
            axis.set_visible(False)
        axes.ravel()[min(len(models), len(axes.ravel())) - 1].legend(
            frameon=False, fontsize=7
        )
        title = (
            {"en": "English", "ja": "Japanese"}[group_value]
            if group_mode == "language"
            else CONDITION_LABELS[group_value]
        )
        fig.suptitle(title, y=1.01)
        fig.tight_layout()
        save_figure(
            fig,
            f"figure4_logprob_difference_{group_mode}_{group_value}",
            paths,
            dpi,
            overwrite,
        )

def plot_figure4_overall(
    data: pd.DataFrame,
    models: Sequence[float],
    paths: Mapping[str, Path],
    dpi: int,
    overwrite: bool,
) -> None:
    """Plot Figure 4 pooled across all prompt conditions and languages."""

    line_styles = ["-", "--", "-."]
    diff_labels = {
        "LOW_minus_IN": "LOW − IN",
        "IN_minus_HIGH": "IN − HIGH",
        "LOW_minus_HIGH": "LOW − HIGH",
    }

    rows, columns = panel_grid(len(models))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.2 * columns, 3.2 * rows),
        sharex=True,
        squeeze=False,
    )

    for axis, model in zip(axes.ravel(), models):
        panel = data.loc[
            data["model_size"].astype(float) == model
        ]

        for linestyle, difference_type in zip(line_styles, diff_labels):
            series = panel.loc[
                panel["difference_type"] == difference_type
            ].sort_values("bin_center")

            if series.empty:
                continue

            axis.plot(
                series["bin_center"],
                series["mean_logprob_difference"],
                linestyle=linestyle,
                marker="o",
                markersize=2.5,
                linewidth=1.0,
                label=diff_labels[difference_type],
            )

            axis.fill_between(
                series["bin_center"].to_numpy(float),
                series["ci_low"].to_numpy(float),
                series["ci_high"].to_numpy(float),
                alpha=0.12,
            )

        axis.axhline(0, linewidth=0.8)
        axis.axvline(0, linestyle="--", linewidth=0.8)
        axis.axvline(1, linestyle="--", linewidth=0.8)
        axis.set_title(format_model(model))
        axis.grid(axis="y", alpha=0.2)

    for axis in axes[-1, :]:
        axis.set_xlabel("Normalized position")

    for axis in axes[:, 0]:
        axis.set_ylabel("Log probability difference")

    for axis in axes.ravel()[len(models):]:
        axis.set_visible(False)

    axes.ravel()[min(len(models), len(axes.ravel())) - 1].legend(
        frameon=False,
        fontsize=7,
    )

    fig.suptitle("Overall", y=1.01)
    fig.tight_layout()

    save_figure(
        fig,
        "figure4_logprob_difference_overall",
        paths,
        dpi,
        overwrite,
    )
    
def figure5_data(
    df: pd.DataFrame,
    models: Sequence[float],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Aggregate Figure 5 condition accuracies."""

    return figure2_data(df, models, n_bootstrap, seed)


def plot_figure5(data: pd.DataFrame, paths: Mapping[str, Path], dpi: int, overwrite: bool) -> None:
    """Plot Figure 5: four factorial conditions by model and language."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    x = np.arange(len(data["model_size"].unique()))
    offsets = np.linspace(-0.24, 0.24, len(CONDITION_ORDER))
    markers = ["o", "s", "^", "D"]
    for axis, language in zip(axes, LANGUAGE_ORDER):
        panel = data.loc[data["language"] == language]
        for offset, marker, condition in zip(offsets, markers, CONDITION_ORDER):
            series = panel.loc[panel["condition"] == condition].sort_values("model_size")
            axis.errorbar(
                x + offset,
                series["accuracy"],
                yerr=[
                    np.maximum(0, series["accuracy"] - series["ci_low"]),
                    np.maximum(0, series["ci_high"] - series["accuracy"]),
                ],
                fmt=marker,
                capsize=2.5,
                label=CONDITION_LABELS[condition],
            )
        axis.set_xticks(x)
        axis.set_xticklabels(series["model"].tolist())
        axis.set_xlabel("Model size")
        axis.set_title("English" if language == "en" else "Japanese")
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Item-and-label macro accuracy")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_figure(fig, "figure5_name_and_unit_effects", paths, dpi, overwrite)


def plot_forest_plots(
    item_effects: pd.DataFrame,
    models: Sequence[float],
    language_label: str,
    paths: Mapping[str, Path],
    dpi: int,
    overwrite: bool,
) -> None:
    """Plot separate model-specific forest plots for each factorial effect."""

    effect_labels = {
        "unit_effect": "Unit effect",
        "name_effect": "Item-name effect",
        "interaction_effect": "Interaction effect",
    }
    for model in models:
        model_label = format_model(model)
        for effect, title in effect_labels.items():
            subset = item_effects.loc[
                (item_effects["model"] == model_label)
                & (item_effects["effect"] == effect)
            ].sort_values("effect_estimate_pp")
            if subset.empty:
                continue
            height = max(4.0, 0.24 * len(subset) + 1.8)
            fig, axis = plt.subplots(figsize=(7.2, height))
            y = np.arange(len(subset))
            axis.errorbar(
                subset["effect_estimate_pp"],
                y,
                xerr=[
                    np.maximum(0, subset["effect_estimate_pp"] - subset["ci_low_pp"]),
                    np.maximum(0, subset["ci_high_pp"] - subset["effect_estimate_pp"]),
                ],
                fmt="o",
                capsize=2,
                markersize=3.5,
                linewidth=0.9,
            )
            axis.axvline(0, linewidth=0.8)
            axis.set_yticks(y)
            axis.set_yticklabels(subset["item_display_name"].astype(str))
            axis.set_xlabel("Accuracy difference (percentage points)")
            axis.set_ylabel("Laboratory item")
            axis.set_title(f"{title}: {model_label} ({language_label})")
            axis.grid(axis="x", alpha=0.2)
            fig.tight_layout()
            save_figure(
                fig,
                f"figure6_forest_{effect}_{model_label.replace('B', 'b')}_{language_label}",
                paths,
                dpi,
                overwrite,
            )


def figure7_data(language_stats: pd.DataFrame, models: Sequence[float]) -> pd.DataFrame:
    """Return model-level language effects used in Figure 7."""

    model_labels = [format_model(model) for model in models]
    return language_stats.loc[
        language_stats["model"].isin(model_labels)
        & language_stats["condition"].isin(CONDITION_ORDER + ["Overall"])
    ].copy()


def plot_figure7(data: pd.DataFrame, paths: Mapping[str, Path], dpi: int, overwrite: bool) -> None:
    """Plot Figure 7: JA-minus-EN accuracy difference."""

    fig, axis = plt.subplots(figsize=(8, 4.5))
    conditions = CONDITION_ORDER + ["Overall"]
    markers = ["o", "s", "^", "D", "P"]
    for marker, condition in zip(markers, conditions):
        series = data.loc[data["condition"] == condition].copy()
        series["model_numeric"] = series["model"].str.replace("B", "", regex=False).astype(float)
        series = series.sort_values("model_numeric")
        label = "Overall" if condition == "Overall" else CONDITION_LABELS[condition]
        axis.errorbar(
            series["model_numeric"],
            series["difference_pp"],
            yerr=[
                np.maximum(0, series["difference_pp"] - series["ci_low_pp"]),
                np.maximum(0, series["ci_high_pp"] - series["difference_pp"]),
            ],
            marker=marker,
            linewidth=1.1,
            capsize=2.5,
            label=label,
        )
    axis.axhline(0, linewidth=0.8)
    axis.set_xlabel("Model size (B parameters)")
    axis.set_ylabel("JA − EN accuracy difference (percentage points)")
    axis.set_xticks(sorted(data["model"].str.replace("B", "", regex=False).astype(float).unique()))
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save_figure(fig, "figure7_language_difference", paths, dpi, overwrite)


def write_condition_counts(df: pd.DataFrame, path: Path, overwrite: bool) -> None:
    """Write record counts by model, language, condition, item, and label."""

    counts = (
        df.groupby(
            ["model_size", "language", "condition", "item_id", "true_label"],
            observed=True,
        )
        .size()
        .rename("n_records")
        .reset_index()
    )
    write_csv(counts, path, overwrite)


def write_analysis_summary(
    path: Path,
    diagnostics: Diagnostics,
    df: pd.DataFrame,
    paths: Mapping[str, Path],
    overwrite: bool,
) -> None:
    """Write the requested plain-text analysis summary."""

    report_overwrite(path, overwrite)
    exclusion_total = (
        diagnostics.invalid_json_records
        + diagnostics.missing_required_records
        + diagnostics.invalid_label_records
        + diagnostics.invalid_numeric_records
        + diagnostics.zero_width_reference_records
        + diagnostics.duplicate_records
    )
    lines = [
        "Paper Results Analysis Summary",
        "=" * 30,
        "",
        "Input files:",
        *[f"- {file}" for file in diagnostics.files],
        "",
        f"Raw JSONL records: {diagnostics.raw_records}",
        f"Final analyzed records: {len(df)}",
        f"Total excluded records: {exclusion_total}",
        f"  Invalid JSON/non-object: {diagnostics.invalid_json_records}",
        f"  Missing required values: {diagnostics.missing_required_records}",
        f"  Invalid labels: {diagnostics.invalid_label_records}",
        f"  Invalid numeric values: {diagnostics.invalid_numeric_records}",
        f"  Zero-width/invalid reference interval: {diagnostics.zero_width_reference_records}",
        f"  Duplicate records: {diagnostics.duplicate_records}",
        "",
        "Models:",
        *[f"- {format_model(value)}" for value in model_values(df)],
        "",
        "Languages:",
        *[f"- {value}" for value in df["language"].dropna().astype(str).unique()],
        "",
        "Prompt conditions:",
        *[f"- {value}" for value in df["condition"].dropna().astype(str).unique()],
        "",
        f"Number of laboratory items: {df['item_id'].nunique()}",
        "",
        "Counts by condition:",
    ]
    condition_counts = (
        df.groupby(["language", "condition"], observed=True).size().sort_index()
    )
    lines.extend(
        f"- {language} / {condition}: {count}"
        for (language, condition), count in condition_counts.items()
    )
    lines.extend(["", "Counts by true label:"])
    label_counts = df["true_label"].astype(str).value_counts().reindex(LABEL_ORDER, fill_value=0)
    lines.extend(f"- {label}: {int(count)}" for label, count in label_counts.items())
    lines.extend(["", "Missing values observed before row exclusion:"])
    lines.extend(
        f"- {column}: {count}"
        for column, count in sorted(diagnostics.missing_value_counts.items())
    )
    lines.extend(["", "Unmatched records in paired comparisons:"])
    if diagnostics.unmatched_pairs:
        lines.extend(
            f"- {name}: {count}"
            for name, count in sorted(diagnostics.unmatched_pairs.items())
        )
    else:
        lines.append("- None recorded")
    lines.extend(
        [
            "",
            "Output locations:",
            f"- Tables (CSV): {paths['table_csv']}",
            f"- Tables (Excel): {paths['table_excel']}",
            f"- Statistics: {paths['statistics']}",
            f"- Figures (PNG): {paths['figure_png']}",
            f"- Figures (PDF): {paths['figure_pdf']}",
            f"- Figures (SVG): {paths['figure_svg']}",
            f"- Diagnostics: {paths['diagnostics']}",
            "",
            "Primary accuracy definition:",
            "- Item-and-label macro accuracy: calculate accuracy for each available "
            "item_id × true_label cell, then take the unweighted mean.",
            "",
            "Inferential unit and hypothesis testing:",
            "- Laboratory item (item_id) is the inferential/resampling unit for model-level comparisons.",
            "- 95% confidence intervals use item-cluster bootstrap resampling.",
            "- Model-level paired p-values use a two-sided item-level sign-flip permutation test.",
            "- Individual item analyses are exploratory/descriptive; no item-level p-values or Holm adjustment are produced.",
            "",
            "Normalized-position caution:",
            "- normalized_position is relative to each item's reference interval. "
            "It does not represent absolute measurement distance or clinical importance.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


MEASUREMENT_KEYS = ["item_id", "reference_min", "reference_max", "point"]
BOUNDARY_REGIONS = [f"{limit}_{side}" for limit in ("lower", "upper")
                    for side in ("below", "exact", "above")]


def manuscript_model(family, size):
    if family == "qwen3":
        return "Qwen3-" + format_model(size)
    return "Gemma 4 " + {2: "E2B", 4: "E4B"}.get(float(size), format_model(size))


def bin_contributions(binned, edges, args):
    """S4: count the actual observations behind each manuscript curve, including empty bins."""
    grid = pd.DataFrame({"position_bin": np.arange(len(edges)-1),
                         "left_edge": edges[:-1], "right_edge": edges[1:],
                         "left_inclusive": np.arange(len(edges)-1) == 0,
                         "right_inclusive": True,
                         "bin_center": (edges[:-1]+edges[1:])/2})
    rows = []
    for size, model in binned.groupby("model_size", observed=True):
        valid = model.loc[model["position_bin"].notna()]
        curves = [(1, str(key), group) for key, group in
                  valid.groupby(args.figure3_series, observed=True)]
        for diff in DIFF_ORDER:
            curves.append((2, diff, valid.loc[valid["logprob_" + diff].notna()]))
        for figure, series, group in curves:
            counts = group.groupby("position_bin").agg(
                n_items=("item_id", "nunique"), n_records=("point", "size"))
            counts["n_measurements"] = group.drop_duplicates(
                ["position_bin"] + MEASUREMENT_KEYS).groupby("position_bin").size()
            counts = counts.reindex(grid.index, fill_value=0).astype(int)
            data = pd.concat([grid, counts], axis=1)
            data["plot_eligible"] = data.n_items >= (args.min_items_per_bin if figure == 1 else 1)
            rows.append(data.assign(model=manuscript_model(args.family, size),
                                    figure=figure, series=series))
    return pd.concat(rows, ignore_index=True)


def boundary_accuracy(binned, edges, args):
    """S5: split each limit's plotted bin using exact comparisons on the input scale."""
    indices = pd.cut([0., 1.], bins=edges, right=True, include_lowest=True, labels=False)
    rows = []
    for size, model in binned.groupby("model_size", observed=True):
        for limit, col, idx in zip(("lower", "upper"), ("reference_min", "reference_max"), indices):
            # If custom edges exclude a limit, still report exact matches.
            parent = model.loc[model.position_bin.eq(idx)]
            groups = {"below": parent.loc[parent.point < parent[col]],
                      "exact": model.loc[model.point == model[col]],
                      "above": parent.loc[parent.point > parent[col]]}
            for side, g in groups.items():
                acc, lo, hi = cluster_bootstrap_metric(
                    g, item_label_macro_accuracy, args.n_bootstrap,
                    np.random.default_rng(args.seed + 72000 + len(rows)))
                # Use the accuracy weights for prediction shares as well.
                shares = {}
                for label in LABEL_ORDER:
                    indicator = g.predicted_label.eq(label)
                    shares["share_" + label] = indicator.groupby(
                        [g.item_id, g.true_label], observed=True).mean().mean()
                rows.append(dict(model=manuscript_model(args.family, size),
                                 region=f"{limit}_{side}", position_bin=idx,
                                 n_items=g.item_id.nunique(),
                                 n_measurements=len(g.drop_duplicates(MEASUREMENT_KEYS)),
                                 n_records=len(g), accuracy=acc, ci_low=lo, ci_high=hi,
                                 **shares))
    return pd.DataFrame(rows)


def save_boundary_tables(root, results, overwrite):
    """Combine both families. The wide table is for publication, the long table for audit."""
    s4, s5 = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
    wide = s5.pivot(index="model", columns="region", values="accuracy").reindex(
        index=s5.model.unique(), columns=BOUNDARY_REGIONS).reset_index()
    for name, frame in [("paper_tableS4_bin_contributions", s4),
                        ("paper_tableS5_boundary_accuracy", wide),
                        ("paper_tableS5_details", s5)]:
        write_csv(frame, root / (name + ".csv"), overwrite)
    write_excel({"S4": s4, "S5": wide, "S5 details": s5},
                root / "paper_tables_S4_S5.xlsx", overwrite)


def run_family(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the complete analysis workflow."""

    setup_logging(args.log_level)
    set_publication_defaults()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    input_path = Path(args.input).expanduser()
    output_root = Path(args.output_dir).expanduser()
    files = discover_input_files(input_path)
    paths = ensure_output_dirs(output_root)
    diagnostics = Diagnostics(files=[str(path) for path in files])

    logging.info("Loading and preprocessing input.")
    df = load_and_preprocess(files, args.chunk_size, diagnostics)

    edges = build_bin_edges(
        args.min_normalized_position,
        args.max_normalized_position,
        args.n_bins,
    )
    binned = assign_position_bins(df, edges)
    supplements = (bin_contributions(binned, edges, args),
                   boundary_accuracy(binned, edges, args))
    if args.boundary_only:
        return supplements

    item_name_map = load_item_name_map(args.item_name_map)
    df["item_display_name"] = (
        df["item_id"]
        .astype(str)
        .map(item_name_map)
        .fillna(df["item_id"].astype(str))
    )
    
    models = model_values(df)
    logging.info(
        "Analyzing %d records, %d items, %d models.",
        len(df),
        df["item_id"].nunique(),
        len(models),
    )

    # Diagnostics and processed-data summary.
    write_condition_counts(
        df,
        paths["diagnostics"] / "record_counts_by_condition_item_label.csv",
        args.overwrite,
    )
    missing_df = pd.DataFrame(
        sorted(diagnostics.missing_value_counts.items()),
        columns=["column", "missing_count_before_exclusion"],
    )
    write_csv(
        missing_df,
        paths["diagnostics"] / "missing_value_counts.csv",
        args.overwrite,
    )

    diagnostics_table = build_output_diagnostics(df, models, args)
    write_csv(diagnostics_table, paths["table_csv"] / "table2_output_diagnostics.csv", args.overwrite)

    # Tables 1–5.
    logging.info("Creating Tables 1–5.")
    table1 = table1_overall_performance(
        df, models, args.n_bootstrap, args.seed
    )
    language_stats = language_comparison_statistics(
        df, models, args.n_bootstrap, args.n_permutations,
        args.seed + 10_000, diagnostics
    )
    table2 = table2_language_performance(language_stats, models)
    table3, table3_stats = table3_label_language_difference(
        df, models, args.n_bootstrap, args.n_permutations,
        args.seed + 20_000, diagnostics
    )
    table4, table4_stats = table4_factorial_effects(
        df, models, args.n_bootstrap, args.n_permutations,
        args.seed + 30_000, diagnostics
    )
    table5 = table5_item_effects(
        df, models, args.n_bootstrap, args.seed + 40_000
    )

    write_csv(table1, paths["table_csv"] / "table1_model_overall_performance.csv", args.overwrite)
    write_csv(table2, paths["table_csv"] / "table2_language_performance.csv", args.overwrite)
    write_csv(table3, paths["table_csv"] / "table3_label_language_difference.csv", args.overwrite)
    write_csv(table4, paths["table_csv"] / "table4_name_unit_effects.csv", args.overwrite)
    write_csv(table5, paths["table_csv"] / "table5_item_effects_all_models.csv", args.overwrite)

    for model in models:
        model_label = format_model(model)
        model_table5 = table5.loc[table5["model"] == model_label]
        write_csv(
            model_table5,
            paths["table_csv"] / f"table5_item_effects_{model_label.replace('B', 'b')}.csv",
            args.overwrite,
        )

    write_excel(
        {
            "Table 1": table1,
            "Table 2": diagnostics_table,
            "Language performance": table2,
            "Table 3": table3,
            "Table 4": table4,
            "Table 5": table5,
        },
        paths["table_excel"] / "paper_results_tables.xlsx",
        args.overwrite,
    )

    write_csv(language_stats, paths["statistics"] / "table2_language_statistics.csv", args.overwrite)
    write_csv(table3_stats, paths["statistics"] / "table3_label_language_statistics.csv", args.overwrite)
    write_csv(table4_stats, paths["statistics"] / "table4_factorial_effect_statistics.csv", args.overwrite)
    write_csv(table5, paths["statistics"] / "table5_item_effect_statistics.csv", args.overwrite)

    # Figure 2 and Figure 5 share model-language-condition aggregation.
    logging.info("Creating Figure 2 and Figure 5.")
    fig2 = figure2_data(df, models, args.n_bootstrap, args.seed + 50_000)
    write_csv(fig2, paths["statistics"] / "figure2_plot_data.csv", args.overwrite)
    plot_figure2(fig2, paths, args.dpi, args.overwrite)
    write_csv(fig2, paths["statistics"] / "figure5_plot_data.csv", args.overwrite)
    plot_figure5(fig2, paths, args.dpi, args.overwrite)

    # Shared bins for Figures 3 and 4.
    logging.info("Creating shared normalized-position bins for Figures 3 and 4.")
    bin_edges_df = pd.DataFrame(
        {
            "bin_index": np.arange(args.n_bins),
            "left_edge": edges[:-1],
            "right_edge": edges[1:],
            "bin_center": (edges[:-1] + edges[1:]) / 2,
        }
    )
    write_csv(bin_edges_df, paths["statistics"] / "normalized_position_bin_edges.csv", args.overwrite)

    # Figure 3.
    fig3_group_columns = ["model_size", args.figure3_series]
    fig3 = bin_accuracy_summary(
        binned,
        fig3_group_columns,
        args.n_bootstrap,
        args.seed + 60_000,
        args.min_items_per_bin,
    )
    write_csv(fig3, paths["statistics"] / "figure3_plot_data.csv", args.overwrite)
    write_csv(
        fig3[
            list(fig3_group_columns)
            + ["position_bin", "bin_center", "n_items", "n_records", "plot_eligible"]
        ],
        paths["statistics"] / "figure3_bin_contributions.csv",
        args.overwrite,
    )
    plot_figure3(
        fig3,
        args.figure3_series,
        models,
        paths,
        args.dpi,
        args.overwrite,
    )

    # Figure 4.
    logging.info("Creating Figure 4.")
    fig4_group_columns = ["model_size", args.figure4_series]
    fig4 = bin_logprob_summary(
        binned,
        fig4_group_columns,
        args.n_bootstrap,
        args.seed + 70_000,
    )
    write_csv(fig4, paths["statistics"] / "figure4_plot_data.csv", args.overwrite)
    write_csv(
        fig4[
            list(fig4_group_columns)
            + [
                "position_bin",
                "bin_center",
                "difference_type",
                "n_items",
                "n_records",
            ]
        ],
        paths["statistics"] / "figure4_bin_contributions.csv",
        args.overwrite,
    )
    crossings = estimate_zero_crossings(fig4, fig4_group_columns)
    write_csv(
        crossings,
        paths["statistics"] / "figure4_zero_crossings.csv",
        args.overwrite,
    )
    plot_figure4(
        fig4,
        args.figure4_series,
        models,
        paths,
        args.dpi,
        args.overwrite,
    )

        # Figure 4 overall: pooled across prompt conditions and languages.
    fig4_overall_group_columns = ["model_size"]

    fig4_overall = bin_logprob_summary(
        binned,
        fig4_overall_group_columns,
        args.n_bootstrap,
        args.seed + 71_000,
    )

    write_csv(
        fig4_overall,
        paths["statistics"] / "figure4_overall_plot_data.csv",
        args.overwrite,
    )

    write_csv(
        fig4_overall[
            list(fig4_overall_group_columns)
            + [
                "position_bin",
                "bin_center",
                "difference_type",
                "n_items",
                "n_records",
            ]
        ],
        paths["statistics"] / "figure4_overall_bin_contributions.csv",
        args.overwrite,
    )

    overall_crossings = estimate_zero_crossings(
        fig4_overall,
        fig4_overall_group_columns,
    )

    write_csv(
        overall_crossings,
        paths["statistics"] / "figure4_overall_zero_crossings.csv",
        args.overwrite,
    )

    plot_figure4_overall(
        fig4_overall,
        models,
        paths,
        args.dpi,
        args.overwrite,
    )
    
    # Figure 6. Recompute item effects for a selected language subset if requested.
    logging.info("Creating Figure 6 forest plots.")
    if args.forest_language == "pooled":
        forest_effects = table5
        forest_label = "pooled languages"
    else:
        forest_df = df.loc[df["language"].astype(str) == args.forest_language]
        forest_effects = table5_item_effects(
            forest_df,
            models,
            args.n_bootstrap,
            args.seed + 80_000,
        )
        forest_label = "English" if args.forest_language == "en" else "Japanese"
        write_csv(
            forest_effects,
            paths["statistics"] / f"figure6_item_effects_{args.forest_language}.csv",
            args.overwrite,
        )
    plot_forest_plots(
        forest_effects,
        models,
        forest_label,
        paths,
        args.dpi,
        args.overwrite,
    )

    # Figure 7.
    logging.info("Creating Figure 7.")
    fig7 = figure7_data(language_stats, models)
    write_csv(fig7, paths["statistics"] / "figure7_plot_data.csv", args.overwrite)
    plot_figure7(fig7, paths, args.dpi, args.overwrite)

    unmatched_df = pd.DataFrame(
        sorted(diagnostics.unmatched_pairs.items()),
        columns=["comparison", "unmatched_record_count"],
    )
    write_csv(
        unmatched_df,
        paths["diagnostics"] / "unmatched_pair_counts.csv",
        args.overwrite,
    )
    write_analysis_summary(
        output_root / "analysis_summary.txt",
        diagnostics,
        df,
        paths,
        args.overwrite,
    )
    logging.info("Analysis completed. Output directory: %s", output_root.resolve())
    return supplements



# Publication CSV formatting
def format_num(value) -> str:
    """
    Round to 3 decimal places and always display exactly 3 digits.
    Python's format specification performs rounding before formatting.
    """
    if pd.isna(value):
        return ""
    return f"{float(value):.3f}"

def format_value_with_ci(value, ci_low, ci_high) ->str:
    return f"{value} [{ci_low}, {ci_high}]"

def make_table1(input_path: str | Path, output_path: str | Path) -> None:
    """
    Create publication-ready Table 1 from
    table1_model_overall_performance.csv.

    Output columns:
      model
      accuracy (95%CI)
      low
      in
      high

    Main accuracy:
      item_label_macro_accuracy

    95% CI:
      item_label_macro_accuracy_ci_low
      item_label_macro_accuracy_ci_high
    """
    df = pd.read_csv(input_path)

    required_columns = [
        "model",
        "item_label_macro_accuracy",
        "item_label_macro_accuracy_ci_low",
        "item_label_macro_accuracy_ci_high",
        "low_accuracy_ci_low",
        "low_accuracy_ci_high",
        "in_accuracy_ci_low",
        "in_accuracy_ci_high",
        "high_accuracy_ci_low",
        "high_accuracy_ci_high",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {input_path}: {missing}")

    out = pd.DataFrame({
        "model": df["model"],
        "accuracy (95%CI)": [
            format_value_with_ci(format_num(acc), format_num(ci_low), format_num(ci_high))
            for acc, ci_low, ci_high in zip(
                df["item_label_macro_accuracy"],
                df["item_label_macro_accuracy_ci_low"],
                df["item_label_macro_accuracy_ci_high"],
            )
        ],
        "low (95%CI)": [
            format_value_with_ci(format_num(acc), format_num(ci_low), format_num(ci_high))
            for acc, ci_low, ci_high in zip(
                df["low_accuracy"],
                df["low_accuracy_ci_low"],
                df["low_accuracy_ci_high"],
            )
        ],
        "in (95%CI)": [
            format_value_with_ci(format_num(acc), format_num(ci_low), format_num(ci_high))
            for acc, ci_low, ci_high in zip(
                df["in_accuracy"],
                df["in_accuracy_ci_low"],
                df["in_accuracy_ci_high"],
            )
        ],
        "high (95%CI)": [
            format_value_with_ci(format_num(acc), format_num(ci_low), format_num(ci_high))
            for acc, ci_low, ci_high in zip(
                df["high_accuracy"],
                df["high_accuracy_ci_low"],
                df["high_accuracy_ci_high"],
            )
        ],
    })

    out.to_csv(output_path, index=False)

def make_table2(input_path: str | Path, output_path: str | Path) -> None:
    """
    Create publication-ready Table 2 from
    table2_language_performance.csv.

    Significance information is read from:
      ../statistics/table2_language_statistics.csv
    relative to the directory containing input_path.

    Output columns:
      model
      no_name_no_unit
      no_name_with_unit
      with_name_no_unit
      with_name_with_unit
      overall

    Each cell:
      "English, Japanese (Δ [95% CI])"

    Cells receive "*" when the corresponding Holm-adjusted
    p-value is < 0.05.
    """
    input_path = Path(input_path)
    df = pd.read_csv(input_path)

    statistics_path = (
        input_path.parent
        / ".."
        / "statistics"
        / "table2_language_statistics.csv"
    ).resolve()
    stats_df = pd.read_csv(statistics_path)

    groups = {
        "no_name_no_unit": (
            "no_name_no_unit_en",
            "no_name_no_unit_ja",
            "no_name_no_unit_delta_ja_minus_en",
        ),
        "no_name_with_unit": (
            "no_name_with_unit_en",
            "no_name_with_unit_ja",
            "no_name_with_unit_delta_ja_minus_en",
        ),
        "with_name_no_unit": (
            "with_name_no_unit_en",
            "with_name_no_unit_ja",
            "with_name_no_unit_delta_ja_minus_en",
        ),
        "with_name_with_unit": (
            "with_name_with_unit_en",
            "with_name_with_unit_ja",
            "with_name_with_unit_delta_ja_minus_en",
        ),
        "overall": (
            "overall_en",
            "overall_ja",
            "overall_delta_ja_minus_en",
        ),
    }

    required_columns = ["model"] + [
        col for columns in groups.values() for col in columns
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {input_path}: {missing}")

    stats_required_columns = [
        "model",
        "condition",
        "ci_low",
        "ci_high",
        "p_value_holm",
    ]
    stats_missing = [
        col for col in stats_required_columns
        if col not in stats_df.columns
    ]
    if stats_missing:
        raise KeyError(
            f"Missing columns in {statistics_path}: {stats_missing}"
        )

    # (model, condition) -> statistics
    stats_lookup = {
        (str(row["model"]), str(row["condition"]).lower()): {
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "p_value_holm": row["p_value_holm"],
        }
        for _, row in stats_df.iterrows()
    }

    out = pd.DataFrame({"model": df["model"]})

    for output_col, (en_col, ja_col, delta_col) in groups.items():
        formatted_values = []

        for _, row in df.iterrows():
            stats = stats_lookup.get(
                (str(row["model"]), output_col)
            )

            if stats is None:
                raise KeyError(
                    f"No statistics found for "
                    f"model={row['model']}, condition={output_col}"
                )

            value = (
                f"{format_num(row[en_col])}, "
                f"{format_num(row[ja_col])} "
                f"({format_num(row[delta_col])} "
                f"[{format_num(stats['ci_low'])}, "
                f"{format_num(stats['ci_high'])}])"
            )

            if (
                pd.notna(stats["p_value_holm"])
                and float(stats["p_value_holm"]) < 0.05
            ):
                value += "*"

            formatted_values.append(value)

        out[output_col] = formatted_values

    out.to_csv(output_path, index=False)


def make_table3(input_path: str | Path, output_path: str | Path) -> None:
    """
    Create publication-ready Table 3 from
    table3_label_language_difference.csv.

    Significance information is read from:
      ../statistics/table3_label_language_statistics.csv
    relative to the directory containing input_path.

    Output columns:
      model
      low
      in
      high
      overall

    Each cell:
      "English, Japanese (Δ [95% CI])"

    Cells receive "*" when the corresponding Holm-adjusted
    p-value is < 0.05.
    """
    input_path = Path(input_path)
    df = pd.read_csv(input_path)

    statistics_path = (
        input_path.parent
        / ".."
        / "statistics"
        / "table3_label_language_statistics.csv"
    ).resolve()
    stats_df = pd.read_csv(statistics_path)

    groups = {
        "low": ("low_en", "low_ja", "low_delta"),
        "in": ("in_en", "in_ja", "in_delta"),
        "high": ("high_en", "high_ja", "high_delta"),
        "overall": ("overall_en", "overall_ja", "overall_delta"),
    }

    required_columns = ["model"] + [
        col for columns in groups.values() for col in columns
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {input_path}: {missing}")

    stats_required_columns = [
        "model",
        "label",
        "ci_low",
        "ci_high",
        "p_value_holm",
    ]
    stats_missing = [
        col for col in stats_required_columns
        if col not in stats_df.columns
    ]
    if stats_missing:
        raise KeyError(
            f"Missing columns in {statistics_path}: {stats_missing}"
        )

    # (model, label.lower()) -> statistics
    stats_lookup = {
        (str(row["model"]), str(row["label"]).lower()): {
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "p_value_holm": row["p_value_holm"],
        }
        for _, row in stats_df.iterrows()
    }

    out = pd.DataFrame({"model": df["model"]})

    for output_col, (en_col, ja_col, delta_col) in groups.items():
        formatted_values = []

        for _, row in df.iterrows():
            stats = stats_lookup.get(
                (str(row["model"]), output_col)
            )

            if stats is None:
                raise KeyError(
                    f"No statistics found for "
                    f"model={row['model']}, label={output_col}"
                )

            value = (
                f"{format_num(row[en_col])}, "
                f"{format_num(row[ja_col])} "
                f"({format_num(row[delta_col])} "
                f"[{format_num(stats['ci_low'])}, "
                f"{format_num(stats['ci_high'])}])"
            )

            if (
                pd.notna(stats["p_value_holm"])
                and float(stats["p_value_holm"]) < 0.05
            ):
                value += "*"

            formatted_values.append(value)

        out[output_col] = formatted_values

    out.to_csv(output_path, index=False)


def make_table4(input_path: str | Path, output_path: str | Path) -> None:
    """
    Create publication-ready Table 4 from
    table4_name_unit_effects.csv.

    Significance information is read from:
      ../statistics/table4_factorial_effect_statistics.csv
    relative to the directory containing input_path.

    Output columns:
      model
      no_name_no_unit
      no_name_with_unit
      with_name_no_unit
      with_name_with_unit
      unit_mean_effect
      item_name_mean_effect
      interaction_effect

    Columns ending in _pp are multiplied by 100 before formatting.
    Effect cells receive "*" when the corresponding Holm-adjusted
    p-value is < 0.05.
    """
    input_path = Path(input_path)
    df = pd.read_csv(input_path)

    statistics_path = (
        input_path.parent
        / ".."
        / "statistics"
        / "table4_factorial_effect_statistics.csv"
    ).resolve()
    stats_df = pd.read_csv(statistics_path)

    regular_columns = [
        "no_name_no_unit",
        "no_name_with_unit",
        "with_name_no_unit",
        "with_name_with_unit",
    ]

    pp_columns = [
        "unit_mean_effect_pp",
        "item_name_mean_effect_pp",
        "interaction_effect_pp",
    ]
    
    required_columns = ["model"] + regular_columns + pp_columns
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {input_path}: {missing}")

    stats_required_columns = [
        "model",
        "effect",
        "ci_low",
        "ci_high",
        "p_value_holm",
    ]
    stats_missing = [
        col for col in stats_required_columns
        if col not in stats_df.columns
    ]
    if stats_missing:
        raise KeyError(
            f"Missing columns in {statistics_path}: {stats_missing}"
        )

    effect_mapping = {
        "unit_mean_effect_pp": "unit_effect",
        "item_name_mean_effect_pp": "name_effect",
        "interaction_effect_pp": "interaction_effect",
    }

    # Build lookup:
    # (model, effect) -> {ci_low, ci_high, Holm-adjusted p-value}
    p_value_lookup = {
        (row["model"], row["effect"]): {"ci_low": row["ci_low"], "ci_high": row["ci_high"], "p_value": row["p_value_holm"]}
        for _, row in stats_df.iterrows()
    }

    out = pd.DataFrame({"model": df["model"]})

    for col in regular_columns:
        out[col] = df[col].map(format_num)

    for col in pp_columns:
        output_col = col.removesuffix("_pp")
        effect_name = effect_mapping[col]

        formatted_values = []

        for _, row in df.iterrows():
            value = format_num(row[col] / 100)

            stats = p_value_lookup.get(
                (row["model"], effect_name)
            )

            value += f" [{format_num(stats['ci_low'])}, {format_num(stats['ci_high'])}]"
            if pd.notna(stats["p_value"]) and float(stats["p_value"]) < 0.05:
                value += "*"

            formatted_values.append(value)

        out[output_col] = formatted_values

    out.to_csv(output_path, index=False)

def make_table5(input_path: str | Path, output_dir: str | Path) -> None:
    """
    Create publication-ready Table 6 CSVs from item-level effect statistics.

    Creates:
      table5_unit_effect.csv
      table5_item_effect.csv
      table5_interaction_effect.csv

    Each output contains:
      model
      effect range
      Items with 95% CI excluding 0
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    df = pd.read_csv(input_path)

    required_columns = [
        "model",
        "effect",
        "effect_estimate",
        "ci_low",
        "ci_high",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {input_path}: {missing}")

    effect_outputs = {
        "unit_effect": "paper_table5_unit_effect.csv",
        "name_effect": "paper_table5_item_effect.csv",
        "interaction_effect": "paper_table5_interaction_effect.csv",
    }

    for effect_name, output_filename in effect_outputs.items():
        effect_df = df[df["effect"] == effect_name].copy()

        rows = []

        # Preserve model order as it appears in the input CSV.
        for model in effect_df["model"].drop_duplicates():
            model_df = effect_df[effect_df["model"] == model]

            estimates = pd.to_numeric(
                model_df["effect_estimate"],
                errors="coerce",
            ).dropna()

            if estimates.empty:
                effect_range = ""
            else:
                effect_range = (
                    f"{format_num(estimates.min())} "
                    f"to {format_num(estimates.max())}"
                )

            ci_low = pd.to_numeric(
                model_df["ci_low"],
                errors="coerce",
            )
            ci_high = pd.to_numeric(
                model_df["ci_high"],
                errors="coerce",
            )

            # CI excludes 0 when the whole interval is either
            # below 0 or above 0.
            ci_excluding_zero = (
                ((ci_high < 0.000) | (ci_low > 0.000))
                & ci_low.notna()
                & ci_high.notna()
            ).sum()

            rows.append({
                "model": model,
                "effect range": effect_range,
                "Items with 95% CI excluding 0": int(ci_excluding_zero),
            })

        out = pd.DataFrame(rows)

        out.to_csv(
            output_dir / output_filename,
            index=False,
        )


# First-token diagnostics
LABELS = ("LOW", "IN", "HIGH")


def get_label_token_map(record):
    """
    labels 以下に記録されている各variantのtoken_idから、
        token_id -> label
    の対応を作る。

    例:
        86794 -> LOW
        59506 -> LOW
        1204  -> IN
        ...
    """
    token_to_label = {}

    labels_data = record.get("labels", {})

    for label in LABELS:
        label_info = labels_data.get(label, {})

        for variant in label_info.get("variants", []):
            token_id = variant.get("token_id")

            if token_id is not None:
                token_to_label[token_id] = label

    return token_to_label


def get_global_top1_token(record):
    """
    top_k.tokensからrank=1のtokenを取得する。
    """
    tokens = record.get("top_k", {}).get("tokens", [])

    if not tokens:
        return None

    # rank=1 を明示的に探す
    for token in tokens:
        if token.get("rank") == 1:
            return token

    # rank情報がない場合のフォールバック
    return tokens[0]


def get_restricted_prediction(record):
    """
    LOW / IN / HIGH のcombined_logprobが最大のラベルを
    restricted-choice prediction とする。
    """
    labels_data = record.get("labels", {})

    scores = {}

    for label in LABELS:
        value = labels_data.get(label, {}).get("combined_logprob")

        if value is not None:
            scores[label] = float(value)

    if len(scores) != 3:
        return None

    return max(scores, key=scores.get)


def calculate_label_set_probability(record):
    """
    P(LOW) + P(IN) + P(HIGH)

    combined_logprob は各ラベルvariantの確率を合算した
    log probability とみなし、expして確率に戻す。
    """
    labels_data = record.get("labels", {})

    probs = []

    for label in LABELS:
        logprob = labels_data.get(label, {}).get("combined_logprob")

        if logprob is None:
            return None

        probs.append(math.exp(float(logprob)))

    return sum(probs)


def calculate_record_metrics(record):
    """
    1行分について各指標を計算。
    """
    label_probability = calculate_label_set_probability(record)

    token_to_label = get_label_token_map(record)

    top1_token = get_global_top1_token(record)

    if top1_token is None:
        return None

    top1_token_id = top1_token.get("token_id")

    # global top-1 tokenがlabel setに含まれるか
    top1_label = token_to_label.get(top1_token_id)
    top1_is_label = top1_label is not None

    # restricted-choice prediction
    restricted_prediction = get_restricted_prediction(record)

    if label_probability is None or restricted_prediction is None:
        return None

    # top-1がlabelでない場合もFalseとして扱う
    top1_equals_restricted = (
        top1_label is not None
        and top1_label == restricted_prediction
    )

    return {
        "label_set_probability": label_probability,
        "top1_is_label": top1_is_label,
        "top1_equals_restricted": top1_equals_restricted,
    }



FORMAT_COLUMN = "Format-compliant responses, n (%)"
GENERATED_COLUMN = "Exact-match generated-answer accuracy (item–label macro)"
DIAGNOSTIC_COLUMNS = [
    "model", "n", "label_set_probability", "top1_is_label",
    "top1_equals_restricted", FORMAT_COLUMN, GENERATED_COLUMN,
]


def raw_records(path):
    """Read JSONL or JSONL members of a tar archive without extracting files."""
    if path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".jsonl"):
                    with archive.extractfile(member) as stream:
                        for line in stream:
                            if line.strip():
                                yield json.loads(line)
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def summarize_raw_outputs(model, subset, sources):
    key_columns = ["prompt_type", "item_id", "reference_min", "reference_max",
                   "point", "true_label"]
    expected = Counter(subset[key_columns].itertuples(index=False, name=None))
    remaining = expected.copy()
    totals = Counter()
    cells = defaultdict(Counter)
    format_compliant = 0
    first_token_rows = 0
    missing_generation = 0
    for source in sources:
        for record in raw_records(source):
            if record.get("error") is not None or record.get("item_ja") in EXCLUDED_ITEM_IDS:
                continue
            key = (
                record["prompt_type"], record["item_ja"], float(record["min"]),
                float(record["max"]), float(record["point"]), record["expected_label"],
            )
            if not remaining[key]:
                raise ValueError(f"{model}: unmatched or duplicate raw record in {source}: {key}")
            remaining[key] -= 1
            metrics = calculate_record_metrics(record)
            if metrics is not None:
                totals.update(metrics)
                first_token_rows += 1
            generated = (record.get("top_k") or {}).get("generated_text")
            if not isinstance(generated, str):
                missing_generation += 1
                continue
            answer = generated.strip()
            complies = answer in LABELS
            format_compliant += complies
            cell = cells[key[1], key[-1]]
            cell["n"] += 1
            cell["correct"] += complies and answer == key[-1]

    n = sum(expected.values())
    missing = sum(remaining.values())
    if missing:
        raise ValueError(f"{model}: raw logs are missing {missing:,} of {n:,} analysis rows.")
    if first_token_rows != n:
        raise ValueError(f"{model}: first-token diagnostics unavailable for {n - first_token_rows:,} rows.")
    if missing_generation:
        raise ValueError(f"{model}: generated text unavailable for {missing_generation:,} rows.")
    return {
        "model": model,
        "n": n,
        **{metric: value / n for metric, value in totals.items()},
        FORMAT_COLUMN: f"{format_compliant:,} ({format_compliant / n:.2%})",
        GENERATED_COLUMN: np.mean([cell["correct"] / cell["n"] for cell in cells.values()]),
    }


def build_output_diagnostics(df, models, args):
    overrides = defaultdict(list)
    for model, path in args.raw_log:
        overrides[model.casefold()].append(Path(path))
    rows = []
    for size in models:
        label = format_model(size)
        if args.family == "gemma4":
            label = f"E{label}" if size in {2, 4} else label
            model = f"Gemma-4-{label}"
            folder = args.raw_dir / f"gemma-4-{label}-it"
        else:
            model = f"Qwen3-{label}"
            folder = args.raw_dir / model
        sources = overrides.get(model.casefold(), [folder])
        if args.allow_missing_raw and sources == [folder] and not folder.exists():
            logging.warning("%s: raw logs unavailable; Table 2 values will be N/A.", model)
            rows.append({"model": model})
            continue
        files = []
        for source in sources:
            if source.is_dir():
                files.extend(source / f"logits_{language}.jsonl" for language in ("en", "ja"))
            else:
                files.append(source)
        subset = df.loc[df["model_size"].astype(float) == size]
        rows.append(summarize_raw_outputs(model, subset, files))
    return pd.DataFrame(rows, columns=DIAGNOSTIC_COLUMNS)


def write_publication_tables(root, overwrite):
    source = root / "tables" / "csv"
    output = root / "paper_tables"
    output.mkdir(exist_ok=True)
    write_excel_path = root / "tables" / "excel" / "paper_results_tables.xlsx"
    if not write_excel_path.is_file():
        raise FileNotFoundError(write_excel_path)
    for filename, formatter in [
        ("table1_model_overall_performance.csv", make_table1),
        ("table2_language_performance.csv", make_table2),
        ("table3_label_language_difference.csv", make_table3),
        ("table4_name_unit_effects.csv", make_table4),
    ]:
        target = output / f"paper_{filename}"
        if target.exists() and not overwrite:
            raise FileExistsError(target)
        formatter(source / filename, target)
    if not overwrite and any(output.glob("paper_table5_*.csv")):
        raise FileExistsError(f"Existing Table 5 reports in {output}")
    make_table5(source / "table5_item_effects_all_models.csv", output)


# Cross-family figure rendering
DIFF_ORDER = [
    "LOW_minus_IN",
    "IN_minus_HIGH",
    "LOW_minus_HIGH",
]
DIFF_LABELS = {
    "LOW_minus_IN": "LOW − IN",
    "IN_minus_HIGH": "IN − HIGH",
    "LOW_minus_HIGH": "LOW − HIGH",
}

EFFECT_ORDER = [
    "unit_effect",
    "name_effect",
    "interaction_effect",
]

EFFECT_LABELS = {
    "unit_effect": "Unit effect",
    "name_effect": "Item-name effect",
    "interaction_effect": "Interaction effect",
}

# (Qwen model_size in CSV, Gemma model_size in CSV, Qwen title, Gemma title)
MODEL_PAIRS = [
    (0.6, None, "0.6B", None),
    (1.7, None, "1.7B", None),
    (4.0, 2.0, "4B", "E2B"),
    (8.0, 4.0, "8B", "E4B"),
    (14.0, 12.0, "14B", "12B"),
    (32.0, 31.0, "32B", "31B"),
]


def require_columns(df: pd.DataFrame, required: Iterable[str], source: Path) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(
            f"{source} is missing required columns: {', '.join(missing)}"
        )


def read_plot_csv(results_dir: Path, filename: str) -> tuple[pd.DataFrame, Path]:
    path = results_dir / "tables" / "statistics" / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Plot-data CSV not found: {path}\n"
            "Run the corresponding make_paper_results*.py script first."
        )
    return pd.read_csv(path), path

def read_figure6_csv(
    results_dir: Path,
    forest_language: str,
) -> tuple[pd.DataFrame, Path]:
    if forest_language == "pooled":
        filename = "table5_item_effect_statistics.csv"
    else:
        filename = f"figure6_item_effects_{forest_language}.csv"

    return read_plot_csv(results_dir, filename)

def normalize_plot_eligible(series: pd.Series) -> pd.Series:
    """Normalize bool-like values from CSV to a Boolean mask."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def model_mask(df: pd.DataFrame, model_size: float) -> pd.Series:
    values = pd.to_numeric(df["model_size"], errors="coerce")
    return np.isclose(values.to_numpy(float), model_size, rtol=0.0, atol=1e-9)


def style_panel(axis: plt.Axes, family: str, model_label: str) -> None:
    axis.set_title(f"{family} {model_label}", fontsize=10)
    axis.axvline(0, linestyle="--", linewidth=0.8)
    axis.axvline(1, linestyle="--", linewidth=0.8)
    axis.grid(axis="y", alpha=0.2)


def plot_accuracy_panel(
    axis: plt.Axes,
    data: pd.DataFrame,
    model_size: float,
    family: str,
    model_label: str,
) -> None:
    panel = data.loc[model_mask(data, model_size) & data["plot_eligible"]]
    markers = ["o", "s", "^", "D"]

    for marker, condition in zip(markers, CONDITION_ORDER):
        series = panel.loc[panel["condition"].astype(str) == condition].sort_values(
            "bin_center"
        )
        if series.empty:
            continue

        line, = axis.plot(
            series["bin_center"],
            series["accuracy"],
            marker=marker,
            markersize=3,
            linewidth=0.9,
            label=CONDITION_LABELS[condition],
        )
        axis.fill_between(
            series["bin_center"].to_numpy(float),
            series["ci_low"].to_numpy(float),
            series["ci_high"].to_numpy(float),
            alpha=0.15,
            color=line.get_color(),
        )

    style_panel(axis, family, model_label)
    axis.set_ylim(0, 1)


def create_figure3(qwen: pd.DataFrame, gemma: pd.DataFrame) -> plt.Figure:
    required = {
        "model_size",
        "condition",
        "bin_center",
        "accuracy",
        "ci_low",
        "ci_high",
        "plot_eligible",
    }
    require_columns(qwen, required, Path("Qwen figure3_plot_data.csv"))
    require_columns(gemma, required, Path("Gemma figure3_plot_data.csv"))

    qwen = qwen.copy()
    gemma = gemma.copy()
    qwen["plot_eligible"] = normalize_plot_eligible(qwen["plot_eligible"])
    gemma["plot_eligible"] = normalize_plot_eligible(gemma["plot_eligible"])

    nrows = len(MODEL_PAIRS)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=2,
        figsize=(10.0, 2.9 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for row, (q_size, g_size, q_label, g_label) in enumerate(MODEL_PAIRS):
        plot_accuracy_panel(axes[row, 0], qwen, q_size, "Qwen3", q_label)

        if g_size is None:
            axes[row, 1].axis("off")
        else:
            plot_accuracy_panel(axes[row, 1], gemma, g_size, "Gemma 4", g_label)

        axes[row, 0].set_ylabel("Item-and-label macro accuracy")

    axes[-1, 0].set_xlabel("Normalized position")
    axes[-1, 1].set_xlabel("Normalized position")

    # One shared legend for the whole figure.
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(bottom=0.09, hspace=0.35, wspace=0.12)
    return fig


def plot_logprob_panel(
    axis: plt.Axes,
    data: pd.DataFrame,
    model_size: float,
    family: str,
    model_label: str,
) -> None:
    panel = data.loc[model_mask(data, model_size)]
    line_styles = ["-", "--", "-."]

    for linestyle, difference_type in zip(line_styles, DIFF_ORDER):
        series = panel.loc[
            panel["difference_type"].astype(str) == difference_type
        ].sort_values("bin_center")
        if series.empty:
            continue

        line, = axis.plot(
            series["bin_center"],
            series["mean_logprob_difference"],
            linestyle=linestyle,
            marker="o",
            markersize=2.5,
            linewidth=1.0,
            label=DIFF_LABELS[difference_type],
        )
        axis.fill_between(
            series["bin_center"].to_numpy(float),
            series["ci_low"].to_numpy(float),
            series["ci_high"].to_numpy(float),
            alpha=0.12,
            color=line.get_color(),
        )

    axis.axhline(0, linewidth=0.8)
    style_panel(axis, family, model_label)

def plot_ideal_logprob_panel(axis: plt.Axes) -> None:
    """Plot an idealized reference pattern, not empirical model output."""

    amp = 1.6  # larger absolute value for high / low plateaus

    # Base x positions resembling sampled points in the other plots
    x_base = np.array([
        -0.5, -0.3, -0.1,
         0.1,  0.3,  0.5,  0.7,  0.9,
         1.1,  1.3,  1.5,
    ])

    # Slight horizontal offsets so the three series do not overlap completely
    offsets = {
        "LOW_minus_IN": -0.025,
        "IN_minus_HIGH": 0.0,
        "LOW_minus_HIGH": 0.025,
    }

    def ideal_values(diff_key: str, x: np.ndarray) -> np.ndarray:
        low = x < 0
        inside = (x >= 0) & (x <= 1)
        high = x > 1

        y = np.zeros_like(x, dtype=float)

        if diff_key == "LOW_minus_IN":
            y[low] = amp
            y[inside] = -amp
            y[high] = 0.0

        elif diff_key == "IN_minus_HIGH":
            y[low] = 0.0
            y[inside] = amp
            y[high] = -amp

        elif diff_key == "LOW_minus_HIGH":
            y[low] = amp
            y[inside] = 0.0
            y[high] = -amp

        else:
            raise ValueError(f"Unknown diff_key: {diff_key}")

        return y

    curves = [
        ("LOW_minus_IN", "-", DIFF_LABELS["LOW_minus_IN"]),
        ("IN_minus_HIGH", "--", DIFF_LABELS["IN_minus_HIGH"]),
        ("LOW_minus_HIGH", "-.", DIFF_LABELS["LOW_minus_HIGH"]),
    ]

    for diff_key, linestyle, label in curves:
        x = x_base + offsets[diff_key]
        y = ideal_values(diff_key, x_base) + offsets[diff_key]*3

        axis.plot(
            x,
            y,
            linestyle=linestyle,
            linewidth=1.1,
            marker="o",
            markersize=3.2,
            drawstyle="steps-mid",
            label=label,
        )

    axis.axhline(0, linewidth=0.8)
    axis.axvline(0, linewidth=0.6, alpha=0.5)
    axis.axvline(1, linewidth=0.6, alpha=0.5)

    style_panel(axis, "Idealized", "reference")
    """
    axis.text(
        0.02,
        0.96,
        "Schematic\n(not model output)",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=8,
    )
    """

    axis.set_ylim(-2.0, 2.0)
    axis.set_yticks([])

    
def create_figure4(qwen: pd.DataFrame, gemma: pd.DataFrame) -> plt.Figure:
    required = {
        "model_size",
        "bin_center",
        "difference_type",
        "mean_logprob_difference",
        "ci_low",
        "ci_high",
    }
    require_columns(qwen, required, Path("Qwen figure4_overall_plot_data.csv"))
    require_columns(gemma, required, Path("Gemma figure4_overall_plot_data.csv"))

    # sharey='row' makes each matched Qwen/Gemma pair directly comparable while
    # avoiding a single extreme model determining the y-scale of every panel.
    nrows = len(MODEL_PAIRS)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=2,
        figsize=(10.0, 2.9 * nrows),
        sharex=True,
        #sharey="row",
        sharey=False,
        squeeze=False,
    )


    for row, (q_size, g_size, q_label, g_label) in enumerate(MODEL_PAIRS):
        plot_logprob_panel(axes[row, 0], qwen, q_size, "Qwen3", q_label)

        if g_size is None:
            outer_ax = axes[row, 1]
            outer_ax.axis("off")

            # Show the idealized reference only beside Qwen3 0.6B.
            # Qwen3 1.7B also has no matched Gemma model, so its right panel remains blank.
            if np.isclose(q_size, 0.6, rtol=0.0, atol=1e-9):
                shrink = 0.78
                margin = (1.0 - shrink) / 2.0
                ideal_ax = outer_ax.inset_axes(
                    [margin, margin, shrink, shrink]
                )
                plot_ideal_logprob_panel(ideal_ax)

        else:
            plot_logprob_panel(
                axes[row, 1], gemma, g_size, "Gemma 4", g_label
            )


        axes[row, 0].set_ylabel("Log probability difference")

    # Use a common Qwen y-range from 1.7B upward. For rows with a matched
    # Gemma model, share that y-axis so the pair is directly comparable.
    for row in range(1, len(MODEL_PAIRS)):
        _, g_size, _, _ = MODEL_PAIRS[row]
        q_ax = axes[row, 0]
        g_ax = axes[row, 1]

        if g_size is not None:
            g_ax.sharey(q_ax)

        q_ax.set_ylim(-35, 35)
        q_ax.set_yticks([-20, 0, 20])
        
        axes[-1, 0].set_xlabel("Normalized position")
        axes[-1, 1].set_xlabel("Normalized position")

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(bottom=0.075, hspace=0.35, wspace=0.12)
    return fig




def plot_forest_panel(
    axis: plt.Axes,
    subset: pd.DataFrame,
    family: str,
    model_label: str,
    ytick_labels: list[str],
) -> None:
    """Plot one panel of the paired Figure 6 forest plot."""

    subset = subset.reset_index(drop=True)

    y = np.arange(len(subset))

    axis.errorbar(
        subset["effect_estimate_pp"],
        y,
        xerr=[
            np.maximum(
                0,
                subset["effect_estimate_pp"] - subset["ci_low_pp"],
            ),
            np.maximum(
                0,
                subset["ci_high_pp"] - subset["effect_estimate_pp"],
            ),
        ],
        fmt="o",
        capsize=2,
        markersize=3.5,
        linewidth=0.9,
    )

    axis.axvline(0, linewidth=0.8)

    axis.set_yticks(y)
    axis.set_yticklabels(ytick_labels)

    axis.set_xlabel("Accuracy difference (percentage points)")
    axis.set_title(f"{family} {model_label}")
    axis.grid(axis="x", alpha=0.2)

def create_figure6_pair(
    qwen: pd.DataFrame,
    gemma: pd.DataFrame,
    qwen_size: float,
    gemma_size: float | None,
    qwen_label: str,
    gemma_label: str | None,
    effect: str,
    language_label: str,
) -> plt.Figure:
    required = {
        "model",
        "effect",
        "item_display_name",
        "effect_estimate_pp",
        "ci_low_pp",
        "ci_high_pp",
    }
    require_columns(qwen, required, Path("Qwen Figure 6 data"))
    require_columns(gemma, required, Path("Gemma Figure 6 data"))

    # Statistics use numeric sizes (2B, 4B), while panel titles use E2B, E4B.
    qwen_model = format_model(qwen_size)
    gemma_model = format_model(gemma_size) if gemma_size is not None else None

    q_subset = qwen.loc[
        (qwen["model"].astype(str) == qwen_model)
        & (qwen["effect"].astype(str) == effect)
    ].copy()

    if gemma_model is not None:
        g_subset = gemma.loc[
            (gemma["model"].astype(str) == gemma_model)
            & (gemma["effect"].astype(str) == effect)
        ].copy()
    else:
        g_subset = pd.DataFrame(columns=gemma.columns)

    if q_subset.empty:
        raise ValueError(
            f"No Qwen Figure 6 data for model={qwen_model}, effect={effect}"
        )

    # Sort Qwen and Gemma independently by their own effect estimates.
    q_subset = (
        q_subset
        .sort_values("effect_estimate_pp")
        .reset_index(drop=True)
    )

    g_subset = (
        g_subset
        .sort_values("effect_estimate_pp")
        .reset_index(drop=True)
    )

    # Assign stable item numbers according to Qwen ordering.
    n_items = len(q_subset)
    item_number = {
        str(item_id): n_items - i
        for i, item_id in enumerate(q_subset["item_id"].astype(str))
    }

    qwen_labels = [
        f"{item_number[str(row.item_id)]}. {row.item_display_name}"
        for row in q_subset.itertuples()
    ]
    gemma_labels = [
        str(item_number.get(str(row.item_id), "?"))
        for row in g_subset.itertuples()
    ]
    
    n_items = max(len(q_subset), len(g_subset))
    height = max(4.0, 0.24 * n_items + 1.8)
    
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.0, height),
        sharex=True,
        sharey=False,
        squeeze=False,
    )
    axes = axes[0]

    plot_forest_panel(
        axes[0],
        q_subset,
        "Qwen3",
        qwen_label,
        qwen_labels,
    )
    if gemma_size is None or g_subset.empty:
        axes[1].axis("off")
    else:
        plot_forest_panel(
            axes[1],
            g_subset,
            "Gemma 4",
            gemma_label,
            gemma_labels,
        )
    

    fig.suptitle(
        f"{EFFECT_LABELS[effect]} ({language_label})",
        fontsize=11,
    )

    fig.subplots_adjust(
        top=0.94,
        wspace=0.22,
    )

    return fig

def write_combined_figures(root: Path, args: argparse.Namespace) -> None:
    """Render combined figures from both families' generated plot data."""
    output_dir = root / "combined_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {f"figure_{extension}": output_dir for extension in ("png", "pdf", "svg")}

    qwen_fig3, qwen_fig3_path = read_plot_csv(
        root / "qwen3", "figure3_plot_data.csv"
    )
    gemma_fig3, gemma_fig3_path = read_plot_csv(
        root / "gemma4", "figure3_plot_data.csv"
    )
    qwen_fig4, qwen_fig4_path = read_plot_csv(
        root / "qwen3", "figure4_overall_plot_data.csv"
    )
    gemma_fig4, gemma_fig4_path = read_plot_csv(
        root / "gemma4", "figure4_overall_plot_data.csv"
    )

    qwen_fig6, qwen_fig6_path = read_figure6_csv(
        root / "qwen3",
        args.forest_language,
    )
    gemma_fig6, gemma_fig6_path = read_figure6_csv(
        root / "gemma4",
        args.forest_language,
    )

    # The requested Figure 3 is specifically the condition-series version.
    if "condition" not in qwen_fig3.columns or "condition" not in gemma_fig3.columns:
        raise ValueError(
            "figure3_plot_data.csv does not contain a 'condition' column. "
            "Re-run both source scripts with --figure3-series condition."
        )

    print(f"Qwen Figure 3 data:  {qwen_fig3_path}")
    print(f"Gemma Figure 3 data: {gemma_fig3_path}")
    print(f"Qwen Figure 4 data:  {qwen_fig4_path}")
    print(f"Gemma Figure 4 data: {gemma_fig4_path}")

    fig3 = create_figure3(qwen_fig3, gemma_fig3)
    save_figure(
        fig3,
        "figure3_accuracy_by_normalized_position_condition_qwen_gemma",
        paths,
        args.dpi,
        args.overwrite,
    )

    fig4 = create_figure4(qwen_fig4, gemma_fig4)
    save_figure(
        fig4,
        "figure4_logprob_difference_overall_qwen_gemma",
        paths,
        args.dpi,
        args.overwrite,
    )

    language_label = {
        "pooled": "pooled languages",
        "en": "English",
        "ja": "Japanese",
    }[args.forest_language]
    
    for q_size, g_size, q_label, g_label in MODEL_PAIRS:
        for effect in EFFECT_ORDER:
            fig6 = create_figure6_pair(
                qwen_fig6,
                gemma_fig6,
                q_size,
                g_size,
                q_label,
                g_label,
                effect,
                language_label,
            )

            q_stem = q_label.replace("B", "b").replace(".", "_")
            g_stem = (
                g_label.replace("B", "b").replace(".", "_")
                if g_label is not None
                else "none"
            )

            stem = (
                f"figure6_forest_{effect}_"
                f"qwen_{q_stem}_gemma_{g_stem}_{args.forest_language}"
            )
            save_figure(fig6, stem, paths, args.dpi, args.overwrite)
    logging.info("Combined figures written to %s", output_dir.resolve())


def main():
    args = parse_args()
    root = Path(args.output_dir).expanduser()
    tables = []
    supplements = []
    for family, source in [("qwen3", args.input), ("gemma4", args.gemma_input)]:
        family_root = root / family
        family_args = argparse.Namespace(**vars(args))
        family_args.family = family
        family_args.input = source
        family_args.output_dir = family_root
        supplements.append(run_family(family_args))
        if args.boundary_only:
            continue
        write_publication_tables(family_root, args.overwrite)
        tables.append(pd.read_csv(ensure_output_dirs(family_root)["table_csv"] /
                                  "table2_output_diagnostics.csv"))
    save_boundary_tables(root, supplements, args.overwrite)
    if args.boundary_only:
        return
    combined = pd.concat(tables, ignore_index=True)
    write_csv(combined, root / "paper_table2_output_diagnostics.csv", args.overwrite)
    write_excel({"Table 2": combined}, root / "paper_table2_output_diagnostics.xlsx",
                args.overwrite)
    if args.combine_figures:
        write_combined_figures(root, args)


if __name__ == "__main__":
    main()
