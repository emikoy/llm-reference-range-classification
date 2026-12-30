#!/usr/bin/env python3
"""Generate balanced numeric range-comparison data from an Excel workbook.

For each row containing a lower and upper reference limit, this script creates
an equal number of LOW, IN, and HIGH examples using :class:`decimal.Decimal`
throughout. LOW/HIGH examples are paired at identical normalized distances
from their corresponding boundaries. IN examples are generated symmetrically
from the lower and upper boundaries, with the center included when needed.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from openpyxl import load_workbook

LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = ("下限", "上限")


@dataclass(frozen=True)
class GeneratedPoint:
    """One quantized point and its derived classification metadata."""

    point: Decimal
    expected_label: str
    normalized_boundary_distance: Decimal
    boundary_type: str
    is_exact_boundary: bool


def parse_decimal(value: Any, *, field_name: str, row_number: int) -> Decimal:
    """Parse a cell value as Decimal without an intermediate float conversion.

    Excel numeric cells may already be Python floats when returned by openpyxl.
    Converting via ``str(value)`` avoids importing the binary floating-point
    expansion into Decimal. For exact decimal preservation, storing the source
    workbook limits as text cells is recommended.
    """
    if value is None or isinstance(value, bool):
        raise ValueError(f"row {row_number}: {field_name} is missing or invalid")
    text = str(value).strip()
    if not text:
        raise ValueError(f"row {row_number}: {field_name} is empty")
    try:
        result = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(
            f"row {row_number}: {field_name}={value!r} is not a valid decimal"
        ) from exc
    if not result.is_finite():
        raise ValueError(f"row {row_number}: {field_name} must be finite")
    return result


def decimal_places(value: Any) -> int:
    """Return the number of decimal places represented by a source value."""
    text = str(value).strip()
    try:
        exponent = Decimal(text).as_tuple().exponent
    except InvalidOperation as exc:
        raise ValueError(f"invalid decimal value: {value!r}") from exc
    return max(0, -exponent)


def quantizer(places: int) -> Decimal:
    """Return the Decimal quantum for ``places`` digits after the decimal."""
    return Decimal("1").scaleb(-places)


def quantize_value(value: Decimal, quantum: Decimal) -> Decimal:
    """Quantize with conventional half-up rounding."""
    return value.quantize(quantum, rounding=ROUND_HALF_UP)


def classify(point: Decimal, minimum: Decimal, maximum: Decimal) -> str:
    """Classify a displayed/quantized point against displayed boundaries."""
    if point < minimum:
        return "LOW"
    if point > maximum:
        return "HIGH"
    return "IN"


def _evenly_spaced(items: Sequence[Any], count: int) -> list[Any]:
    """Select ``count`` items across the full ordered sequence deterministically."""
    if count < 0 or count > len(items):
        raise ValueError("count must be between zero and len(items)")
    if count == 0:
        return []
    if count == 1:
        return [items[len(items) // 2]]
    indexes = [(i * (len(items) - 1)) // (count - 1) for i in range(count)]
    return [items[index] for index in indexes]


def _outside_pairs(
    minimum: Decimal,
    maximum: Decimal,
    quantum: Decimal,
    max_pairs: int,
) -> list[tuple[GeneratedPoint, GeneratedPoint]]:
    """Create LOW/HIGH pairs at identical boundary-normalized distances."""
    width = maximum - minimum
    pairs: list[tuple[GeneratedPoint, GeneratedPoint]] = []
    seen: set[tuple[Decimal, Decimal]] = set()

    # At most max_pairs useful pairs are needed; distances start one quantum out.
    for step in range(1, max_pairs + 1):
        distance = quantum * step
        low = quantize_value(minimum - distance, quantum)
        high = quantize_value(maximum + distance, quantum)
        if low < 0:
            continue  # Exclude both members of this distance pair.
        key = (low, high)
        if key in seen:
            continue
        seen.add(key)
        if classify(low, minimum, maximum) != "LOW":
            continue
        if classify(high, minimum, maximum) != "HIGH":
            continue
        normalized = distance / width
        pairs.append(
            (
                GeneratedPoint(low, "LOW", normalized, "lower", False),
                GeneratedPoint(high, "HIGH", normalized, "upper", False),
            )
        )
    return pairs


def _inside_symmetric_groups(
    minimum: Decimal,
    maximum: Decimal,
    quantum: Decimal,
    include_exact_boundaries: bool,
) -> list[tuple[GeneratedPoint, ...]]:
    """Create ordered symmetric IN groups, plus an optional center singleton."""
    width = maximum - minimum
    groups: list[tuple[GeneratedPoint, ...]] = []
    seen: set[Decimal] = set()

    start_step = 0 if include_exact_boundaries else 1
    max_step = int((width / (Decimal(2) * quantum)).to_integral_value(rounding="ROUND_FLOOR"))

    for step in range(start_step, max_step + 1):
        distance = quantum * step
        lower = quantize_value(minimum + distance, quantum)
        upper = quantize_value(maximum - distance, quantum)
        if lower > upper:
            break
        if lower == upper:
            if lower not in seen and classify(lower, minimum, maximum) == "IN":
                seen.add(lower)
                groups.append(
                    (
                        GeneratedPoint(
                            lower,
                            "IN",
                            distance / width,
                            "center",
                            lower == minimum or lower == maximum,
                        ),
                    )
                )
            continue

        if lower in seen or upper in seen:
            continue
        if classify(lower, minimum, maximum) != "IN" or classify(upper, minimum, maximum) != "IN":
            continue
        seen.update((lower, upper))
        groups.append(
            (
                GeneratedPoint(
                    lower,
                    "IN",
                    distance / width,
                    "lower",
                    lower == minimum,
                ),
                GeneratedPoint(
                    upper,
                    "IN",
                    distance / width,
                    "upper",
                    upper == maximum,
                ),
            )
        )
    return groups


def _choose_inside_points(
    groups: Sequence[tuple[GeneratedPoint, ...]], count: int
) -> list[GeneratedPoint] | None:
    """Choose exactly ``count`` IN points while preserving lower/upper symmetry."""
    pair_groups = [group for group in groups if len(group) == 2]
    center_groups = [group for group in groups if len(group) == 1]

    need_center = count % 2 == 1
    if need_center and not center_groups:
        return None
    pair_count = count // 2
    if pair_count > len(pair_groups):
        return None

    chosen: list[GeneratedPoint] = []
    for group in _evenly_spaced(pair_groups, pair_count):
        chosen.extend(group)
    if need_center:
        chosen.extend(center_groups[-1])
    return sorted(chosen, key=lambda item: item.point)


def generate_points_for_range(
    minimum: Decimal,
    maximum: Decimal,
    decimal_place_count: int,
    max_per_class: int,
    include_exact_boundaries: bool,
) -> list[GeneratedPoint]:
    """Generate balanced LOW/IN/HIGH points for one reference range."""
    if max_per_class <= 0:
        raise ValueError("max_per_class must be positive")
    quantum = quantizer(decimal_place_count)
    minimum_q = quantize_value(minimum, quantum)
    maximum_q = quantize_value(maximum, quantum)
    if minimum_q < 0:
        raise ValueError("minimum must be non-negative")
    if minimum_q >= maximum_q:
        raise ValueError("minimum must be smaller than maximum after quantization")

    outside = _outside_pairs(minimum_q, maximum_q, quantum, max_per_class)
    inside_groups = _inside_symmetric_groups(
        minimum_q, maximum_q, quantum, include_exact_boundaries
    )
    available_inside = sum(len(group) for group in inside_groups)
    target = min(max_per_class, len(outside), available_inside)

    inside: list[GeneratedPoint] | None = None
    while target > 0:
        inside = _choose_inside_points(inside_groups, target)
        if inside is not None:
            break
        target -= 1
    if target == 0 or inside is None:
        return []

    selected_pairs = _evenly_spaced(outside, target)
    points = [point for pair in selected_pairs for point in pair] + inside

    # Duplicate elimination is based on the displayed (quantized) point.
    unique: dict[Decimal, GeneratedPoint] = {}
    for point in points:
        unique.setdefault(point.point, point)
    points = list(unique.values())

    counts = {label: sum(p.expected_label == label for p in points) for label in ("LOW", "IN", "HIGH")}
    if len(set(counts.values())) != 1 or counts["LOW"] != target:
        raise RuntimeError(f"internal balancing error: {counts}")

    return sorted(points, key=lambda item: item.point)


def _json_safe(value: Any) -> Any:
    """Convert workbook values to JSON-compatible values without using float math."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def iter_workbook_records(
    input_path: Path,
    *,
    sheet_name: str | None,
    max_per_class: int,
    include_exact_boundaries: bool,
    strict: bool,
) -> Iterator[dict[str, Any]]:
    """Yield flat JSONL records generated from workbook rows."""
    workbook = load_workbook(input_path, data_only=True, read_only=True)
    worksheet = workbook[sheet_name] if sheet_name else workbook.active
    rows = worksheet.iter_rows(values_only=True)
    try:
        header_row = next(rows)
    except StopIteration as exc:
        raise ValueError("input workbook is empty") from exc

    headers = [str(value).strip() if value is not None else "" for value in header_row]
    missing = [name for name in REQUIRED_COLUMNS if name not in headers]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")

    for row_number, row in enumerate(rows, start=2):
        source = {headers[i]: _json_safe(value) for i, value in enumerate(row) if i < len(headers) and headers[i]}
        if all(value is None for value in row):
            continue
        try:
            item_ja = row[headers.index("item_ja")]
            item_en = row[headers.index("item_en")]
            unit_ja = row[headers.index("unit_ja")]
            unit_en = row[headers.index("unit_en")]
            raw_min = row[headers.index("下限")]
            raw_max = row[headers.index("上限")]
            minimum = parse_decimal(raw_min, field_name="下限", row_number=row_number)
            maximum = parse_decimal(raw_max, field_name="上限", row_number=row_number)
            places = max(decimal_places(raw_min), decimal_places(raw_max))
            quantum = quantizer(places)
            minimum_q = quantize_value(minimum, quantum)
            maximum_q = quantize_value(maximum, quantum)
            generated = generate_points_for_range(
                minimum,
                maximum,
                places,
                max_per_class,
                include_exact_boundaries,
            )
            if not generated:
                raise ValueError("no balanced LOW/IN/HIGH set can be generated")
        except (ValueError, RuntimeError) as exc:
            if strict:
                raise
            LOGGER.warning("Skipping row %d: %s", row_number, exc)
            continue

        for point in generated:
            # Reclassify from the final displayed value, as required.
            expected_label = classify(point.point, minimum_q, maximum_q)
            yield {
#                **source,
                "item_ja": item_ja,
                "item_en": item_en,
                "unit_ja": unit_ja,
                "unit_en": unit_en,
                "point": format(point.point, "f"),
                "min": format(minimum_q, "f"),
                "max": format(maximum_q, "f"),
                "expected_label": expected_label,
                "decimal_places": places,
                "normalized_boundary_distance": format(
                    point.normalized_boundary_distance, "f"
                ),
                "boundary_type": point.boundary_type,
                "is_exact_boundary": point.is_exact_boundary,
            }


def write_jsonl(records: Iterable[Mapping[str, Any]], output_path: Path) -> int:
    """Write records as UTF-8 JSON Lines and return the number written."""
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .xlsx workbook")
    parser.add_argument("output", type=Path, help="Output .jsonl file")
    parser.add_argument("--sheet", help="Worksheet name (default: active sheet)")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=100,
        help="Maximum generated records per class and input row (default: 100)",
    )
    boundary_group = parser.add_mutually_exclusive_group()
    boundary_group.add_argument(
        "--include-exact-boundaries",
        action="store_true",
        help="Allow point == min and point == max as IN examples",
    )
    boundary_group.add_argument(
        "--exclude-exact-boundaries",
        action="store_true",
        help="Exclude point == min and point == max (default)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop on the first invalid row instead of logging and skipping it",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.max_per_class <= 0:
        raise SystemExit("--max-per-class must be positive")
    if not args.input.is_file():
        raise SystemExit(f"input file does not exist: {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    records = iter_workbook_records(
        args.input,
        sheet_name=args.sheet,
        max_per_class=args.max_per_class,
        include_exact_boundaries=args.include_exact_boundaries,
        strict=args.strict,
    )
    count = write_jsonl(records, args.output)
    LOGGER.info("Wrote %d records to %s", count, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
