# Gemma 4 version of long_format.py
# Input directories: gemma-4-2B-it, gemma-4-E4B-it, gemma-4-12B-it, gemma-4-31B-it

import json
from pathlib import Path
from typing import Any


GEMMA_MODELS = [
    ("2", "E2B"),
    ("4", "E4B"),
    ("12", "12B"),
    ("31", "31B"),
]
LANGUAGES = ["en", "ja"]
LABELS = ("LOW", "IN", "HIGH")


def get_predicted_label(record: dict[str, Any]) -> str | None:
    """
    labels フィールドの label_rank に基づいて予測ラベルを取得する。

    labels が利用できない場合は、top_k.generated_text が
    LOW / IN / HIGH のいずれかであれば、それを使用する。
    """
    labels = record.get("labels")

    if isinstance(labels, dict):
        ranked_labels: list[tuple[int, str]] = []

        for label in LABELS:
            label_data = labels.get(label)

            if not isinstance(label_data, dict):
                continue

            label_rank = label_data.get("label_rank")

            if isinstance(label_rank, int):
                ranked_labels.append((label_rank, label))

        if ranked_labels:
            return min(ranked_labels)[1]

    top_k = record.get("top_k")
    if isinstance(top_k, dict):
        generated_text = top_k.get("generated_text")

        if isinstance(generated_text, str):
            normalized = generated_text.strip().upper()

            if normalized in LABELS:
                return normalized

    return None


def get_combined_logprobs(
    record: dict[str, Any],
) -> dict[str, float | None]:
    """
    labels フィールドから LOW / IN / HIGH の combined_logprob を取得する。

    labels または combined_logprob がない場合、そのラベルの値は None とする。
    """
    labels = record.get("labels")
    logprobs: dict[str, float | None] = {
        label: None for label in LABELS
    }

    if not isinstance(labels, dict):
        return logprobs

    for label in LABELS:
        label_data = labels.get(label)

        if not isinstance(label_data, dict):
            continue

        combined_logprob = label_data.get("combined_logprob")

        if isinstance(combined_logprob, (int, float)):
            logprobs[label] = float(combined_logprob)

    return logprobs


def get_name_representation(prompt_type: str) -> str:
    """
    prompt_type から検査項目名の表記方法を取得する。

    例:
        en_no_unit         -> none
        en_with_unit       -> none
        en_with_name_unit  -> abbreviation
        ja_with_name_unit  -> full
    """
    if "with_name" not in prompt_type:
        return "none"

    if prompt_type.startswith("en_"):
        return "abbreviation"

    if prompt_type.startswith("ja_"):
        return "full"

    return "unknown"


def get_item_name(record: dict[str, Any], language: str) -> str | None:
    """
    言語に応じた検査項目名を返す。
    """
    if language == "en":
        return record.get("item_en")

    if language == "ja":
        return record.get("item_ja")

    return None


def get_unit(record: dict[str, Any], language: str) -> str | None:
    """
    言語に応じた単位を返す。
    """
    if language == "en":
        return record.get("unit_en")

    if language == "ja":
        return record.get("unit_ja")

    return None


def get_item_id(record: dict[str, Any]) -> str | int | None:
    """
    明示的な item_id があれば使用する。
    なければ item_ja を項目識別子として使用する。
    """
    if record.get("item_id") is not None:
        return record["item_id"]

    return record.get("item_ja")


def make_output_record(
    record: dict[str, Any],
    model_size: str,
    language: str,
) -> dict[str, Any]:
    prompt_type = record.get("prompt_type", "")
    predicted_label = get_predicted_label(record)
    true_label = record.get("expected_label")

    return {
        "model_size": model_size,
        "language": language,
        "prompt_type": prompt_type,
        "item_id": get_item_id(record),
        "item_name": get_item_name(record, language),
        "name_representation": get_name_representation(prompt_type),
        "unit": get_unit(record, language),
        "point": record.get("point"),
        "reference_min": record.get("min"),
        "reference_max": record.get("max"),
        "true_label": true_label,
        "predicted_label": predicted_label,
        "logprobs": get_combined_logprobs(record),
        "correct": (
            predicted_label == true_label
            if predicted_label is not None and true_label is not None
            else None
        ),
        "normalized_distance": record.get(
            "normalized_boundary_distance"
        ),
    }


def main() -> None:
    output_path = Path("logit_long_format_gemma4.jsonl")

    input_record_count = 0
    output_record_count = 0
    error_count = 0

    with output_path.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        for model_size, directory_size in GEMMA_MODELS:
            for language in LANGUAGES:
                input_path = Path(
                    f"data/processed/logit/"
                    f"gemma-4-{directory_size}-it/"
                    f"logits_{language}.jsonl"
                )

                if not input_path.exists():
                    print(f"Warning: file not found: {input_path}")
                    continue

                with input_path.open(
                    mode="r",
                    encoding="utf-8",
                ) as input_file:
                    for line_number, line in enumerate(
                        input_file,
                        start=1,
                    ):
                        input_record_count += 1

                        if not line.strip():
                            continue

                        try:
                            input_record = json.loads(line)

                            if not isinstance(input_record, dict):
                                raise ValueError(
                                    "The JSONL line must contain "
                                    "a JSON object."
                                )

                            output_record = make_output_record(
                                record=input_record,
                                model_size=model_size,
                                language=language,
                            )

                            output_file.write(
                                json.dumps(
                                    output_record,
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            output_record_count += 1

                        except (
                            json.JSONDecodeError,
                            TypeError,
                            ValueError,
                        ) as exc:
                            error_count += 1
                            print(
                                f"Error: {input_path}, "
                                f"line {line_number}: {exc}"
                            )

    print(f"Input records:  {input_record_count}")
    print(f"Output records: {output_record_count}")
    print(f"Errors:         {error_count}")
    print(f"Output file:    {output_path}")


if __name__ == "__main__":
    main()
