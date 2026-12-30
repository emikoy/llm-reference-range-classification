#!/usr/bin/env python3
"""Expand JSONL measurement data into prompts from a template file.

Template files may be either a JSON array or JSONL.  Each template object must
contain ``type`` and ``template`` strings.  Placeholders are resolved from the
input object. Missing or blank language-specific fields (_en/_ja) fall back
to the other language; if both are blank, a warning is emitted and an empty
string is substituted. For the nested format consumed by the logit scripts, parent
fields and each member of ``data`` are merged.  ``v`` is provided as an alias
for ``point`` for concise templates.
"""

from __future__ import annotations

import argparse
import json
import string
import sys
from pathlib import Path
from typing import Any, Iterable


class InputError(ValueError):
    """Raised when an input or template record is invalid."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create one JSONL record per expanded prompt.")
    parser.add_argument("--input", required=True, type=Path, help="Input measurement JSONL file")
    parser.add_argument("--templates", required=True, type=Path, help="Template JSON or JSONL file")
    parser.add_argument("--output", required=True, type=Path, help="Output prompt JSONL file")
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[tuple[int, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield line_number, json.loads(line)
                except json.JSONDecodeError as exc:
                    raise InputError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc


def load_templates(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        records = [record for _, record in read_jsonl(path)]
    else:
        records = document if isinstance(document, list) else [document]

    templates: list[dict[str, str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise InputError(f"template {index}: must be an object")
        if not isinstance(record.get("type"), str) or not isinstance(record.get("template"), str):
            raise InputError(f"template {index}: 'type' and 'template' must be strings")
        templates.append({"type": record["type"], "template": record["template"]})
    if not templates:
        raise InputError("template file contains no templates")
    return templates


def measurement_rows(record: Any, line_number: int) -> Iterable[dict[str, Any]]:
    if not isinstance(record, dict):
        raise InputError(f"input line {line_number}: must be an object")
    if "data" not in record:
        yield record
        return
    if not isinstance(record["data"], list):
        raise InputError(f"input line {line_number}: 'data' must be a list")
    parent = {key: value for key, value in record.items() if key != "data"}
    for data_index, child in enumerate(record["data"]):
        if not isinstance(child, dict):
            raise InputError(f"input line {line_number}, data {data_index}: must be an object")
        yield {**parent, **child}


def is_blank(value: Any) -> bool:
    """Treat null and empty or whitespace-only strings as missing."""
    return value is None or (isinstance(value, str) and not value.strip())


def resolve_value(field_name: str, values: dict[str, Any], context: str = "") -> Any:
    """Resolve a language-specific field, falling back to the other language."""
    if field_name.endswith(("_en", "_ja")):
        value = values.get(field_name)
        if not is_blank(value):
            return value
        other_field = field_name[:-3] + ("_ja" if field_name.endswith("_en") else "_en")
        other_value = values.get(other_field)
        if not is_blank(other_value):
            return other_value
        prefix = f"{context}: " if context else ""
        print(
            f"WARNING: {prefix}both {field_name!r} and {other_field!r} "
            "are missing or blank; substituting an empty string",
            file=sys.stderr,
        )
        return ""
    if field_name not in values:
        raise InputError(f"placeholder {field_name!r} is absent from the input record")
    return values[field_name]


def render(
    template: str, values: dict[str, Any], context: str = ""
) -> tuple[str, dict[str, Any]]:
    parts: list[str] = []
    placeholders: dict[str, Any] = {}
    position = 0
    for literal, field_name, format_spec, conversion in string.Formatter().parse(template):
        parts.append(literal)
        position += len(literal)
        if field_name is None:
            continue
        if not field_name or "." in field_name or "[" in field_name:
            raise InputError(f"unsupported placeholder: {field_name!r}")
        value = resolve_value(field_name, values, context)
        converted = string.Formatter().convert_field(value, conversion) if conversion else value
        rendered = string.Formatter().format_field(converted, format_spec)
        start = position
        parts.append(rendered)
        position += len(rendered)
        placeholders[field_name] = {
            "start": start,
            "end": position,
        }
    return "".join(parts), placeholders


def main() -> int:
    args = parse_args()
    try:
        templates = load_templates(args.templates)
        with args.output.open("w", encoding="utf-8") as output:
            for line_number, record in read_jsonl(args.input):
                for row_index, values in enumerate(measurement_rows(record, line_number)):
                    values = dict(values)
#                    if "point" in values:
#                        values.setdefault("v", values["point"])
                    for prompt_template in templates:
                        context = f"input line {line_number}, row {row_index + 1}, template {prompt_template['type']!r}"
                        prompt, placeholders = render(prompt_template["template"], values, context)
                        json.dump(
                            {"type": prompt_template["type"], "prompt": prompt, "placeholders": placeholders, "record": record},
                            output,
                            ensure_ascii=False,
                        )
                        output.write("\n")
    except (OSError, InputError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
