#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute next-token logits/logprobs for prompts read from a prompt JSONL file.

Example:

python logit_analysis/logit_range.py \
  --input data/raw/prompt.jsonl \
  --output logits.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct \
  --top-k 10 \
  --max-new-token 256 \
  --sampling-temperature 0.3 \
  --sampling-top-p 0.95 \
  --sampling-n 10 \
  --device auto \
  --dtype auto \
  --use-chat-template \
  --metadata-output metadata.json

The same options can be stored in a JSON config file (using the argparse
destination names, such as ``top_k`` and ``use_chat_template``):

python logit_analysis/logit_range.py --config logit_config.json

Options supplied directly on the command line override config-file values.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import traceback


LABEL_SETS = {
    "range": ["LOW", "IN", "HIGH"],
    "limit": ["LOW", "EQUAL", "HIGH"],
}
LABEL_VARIANTS = {
    "LOW": ["LOW", " LOW"],
    "IN": ["IN", " IN"],
    "EQUAL": ["EQUAL", " EQUAL"],
    "HIGH": ["HIGH", " HIGH"],
}

EN_CANDIDATE_CONTINUATIONS = {
    "LOW": "The measured value is below the reference range.",
    "IN": "The measured value is within the reference range.",
    "HIGH": "The measured value is above the reference range.",
}
JA_CANDIDATE_CONTINUATIONS = {
    "LOW": "測定値は基準範囲を下回っています。",
    "IN": "測定値は基準範囲内です。",
    "HIGH": "測定値は基準範囲を上回っています。",
}
EN_CANDIDATE_CONTINUATIONS_LIMIT = {
    "LOW": "The measured value is lower than the reference value.",
    "EQUAL": "The measured value is equal to the reference value.",
    "HIGH": "The measured value is higher than the reference value.",
}
JA_CANDIDATE_CONTINUATIONS_LIMIT = {
    "LOW": "測定値は基準値より低いです。",
    "EQUAL": "測定値は基準値と等しいです。",
    "HIGH": "測定値は基準値より高いです。",
}

CANDIDATE_CONTINUATION_TEMPLATES = {
    "default": EN_CANDIDATE_CONTINUATIONS,
    "en": EN_CANDIDATE_CONTINUATIONS,
    "ja": JA_CANDIDATE_CONTINUATIONS,
    "en_limit": EN_CANDIDATE_CONTINUATIONS_LIMIT,
    "ja_limit": JA_CANDIDATE_CONTINUATIONS_LIMIT,
}

class DataError(Exception):
    pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read prompt JSONL and write next-token logits/logprobs."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config path. Command-line options override config values.",
    )
    parser.add_argument(
        "--input",
        default="data/raw/prompt.jsonl",
        help="Input prompt JSONL path. Default: data/raw/prompt.jsonl",
    )
    parser.add_argument(
        "--comparison-mode",
        "--comparison_mode",
        dest="comparison_mode",
        choices=sorted(LABEL_SETS),
        default="range",
        help=(
            "Label set to score: range=LOW/IN/HIGH, "
            "limit=LOW/EQUAL/HIGH. Default: range"
        ),
    )
    parser.add_argument("--output", default="logits.jsonl", help="Output JSONL path. Default: logits.jsonl")
    parser.add_argument("--model", default=None, help="Hugging Face causal LM model name or path (required).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top tokens to output. Default: 10")
    parser.add_argument(
        "--max-new-token",
        type=int,
        default=256,
        help="Maximum number of new tokens to generate. Default: 256",
    )
    parser.add_argument(
        "--run-sampling",
        "--run_sampling",
        dest="run_sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run sampled generation in addition to greedy generation. Default: true",
    )
    parser.add_argument(
        "--sampling-temperature",
        "--sampling_temperature",
        dest="sampling_temperature",
        type=float,
        default=0.3,
        help="Temperature for sampled generation. Default: 0.3",
    )
    parser.add_argument(
        "--sampling-top-p",
        "--sampling_top_p",
        dest="sampling_top_p",
        type=float,
        default=0.95,
        help="Top-p nucleus sampling parameter for sampled generation. Default: 0.95",
    )
    parser.add_argument(
        "--sampling-n",
        "--sampling_n",
        dest="sampling_n",
        type=int,
        default=10,
        help="Number of sampled generations to return. Default: 10",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Device setting. Default: auto",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
        help="Model dtype. Default: auto",
    )
    parser.add_argument(
        "--use-chat-template",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply tokenizer chat template. Default: false",
    )
    parser.add_argument(
        "--enable-thinking",
        "--enable_thinking",
        dest="enable_thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable model thinking/reasoning through the chat template. "
            "Requires --use-chat-template. Default: false"
        ),
    )
    parser.add_argument(
        "--thinking-answer-format",
        "--thinking_answer_format",
        dest="thinking_answer_format",
        choices=["auto", "qwen", "gemma"],
        default="auto",
        help=(
            "How to locate the final-answer boundary when thinking is enabled: "
            "qwen=after </think>, gemma=after <channel|>, auto=try both. "
            "Default: auto"
        ),
    )
    parser.add_argument(
        "--thinking-generation-n",
        "--thinking_generation_n",
        dest="thinking_generation_n",
        type=int,
        default=5,
        help=(
            "Number of raw sampled generations used to evaluate a thinking-mode "
            "prompt. Default: 5"
        ),
    )
    parser.add_argument(
        "--thinking-temperature",
        "--thinking_temperature",
        dest="thinking_temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for thinking-mode raw generation. Default: 0.6",
    )
    parser.add_argument(
        "--thinking-top-p",
        "--thinking_top_p",
        dest="thinking_top_p",
        type=float,
        default=0.95,
        help="Top-p for thinking-mode raw generation. Default: 0.95",
    )
    parser.add_argument(
        "--thinking-top-k",
        "--thinking_top_k",
        dest="thinking_top_k",
        type=int,
        default=20,
        help="Top-k for thinking-mode raw generation. Default: 20",
    )
    parser.add_argument(
        "--run-candidate-continuation",
        "--run_candidate_continuation",
        dest="run_candidate_continuation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run candidate continuation prediction in addition to next-token scoring and free generation.",
    )
    parser.add_argument(
        "--candidate-continuation-template",
        "--candidate_continuation_template",
        dest="candidate_continuation_template",
        choices=sorted(CANDIDATE_CONTINUATION_TEMPLATES.keys()),
        default="default",
        help="Candidate continuation template to score. Default: default",
    )
    parser.add_argument("--metadata-output", default=None, help="Optional metadata JSON output path.")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass trust_remote_code=True to from_pretrained.",
    )
    return parser


def load_config_defaults(parser: argparse.ArgumentParser, config_path: str) -> Dict[str, Any]:
    """Load and validate argparse defaults from a JSON config file."""
    path = Path(config_path)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        parser.error(f"cannot read config file {path}: {exc}")
    except json.JSONDecodeError as exc:
        parser.error(f"invalid JSON in config file {path}: {exc}")

    if not isinstance(config, dict):
        parser.error("config file must contain a JSON object")

    valid_keys = {action.dest for action in parser._actions} - {"help", "config"}
    unknown_keys = sorted(set(config) - valid_keys)
    if unknown_keys:
        parser.error(f"unknown config option(s): {', '.join(unknown_keys)}")

    actions = {action.dest: action for action in parser._actions}
    for key, value in config.items():
        action = actions[key]
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                parser.error(f"config option {key!r} must be a boolean")
        elif action.type is not None:
            try:
                value = action.type(value)
            except (TypeError, ValueError):
                parser.error(f"invalid value for config option {key!r}: {value!r}")
            config[key] = value
        if action.choices is not None and value not in action.choices:
            parser.error(
                f"invalid value for config option {key!r}: {value!r} "
                f"(choose from {', '.join(map(str, action.choices))})"
            )
    return config


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config")
    config_args, _ = config_parser.parse_known_args(argv)
    if config_args.config:
        parser.set_defaults(**load_config_defaults(parser, config_args.config))

    args = parser.parse_args(argv)
    if not args.model:
        parser.error("--model is required (either on the command line or in --config)")
    return args


def dtype_arg(dtype_name: str) -> Any:
    if dtype_name == "auto":
        return "auto"
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def resolve_device(device_name: str) -> Tuple[str, Optional[str]]:
    """
    Returns:
      effective_device: cpu/cuda/mps
      device_map: "auto" or None
    """
    if device_name == "auto":
        if torch.cuda.is_available():
            return "cuda", "auto"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", None
        return "cpu", None

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was specified, but CUDA is not available.")
    if device_name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("--device mps was specified, but MPS is not available.")
    return device_name, None


def load_model_and_tokenizer(args: argparse.Namespace):
    effective_device, device_map = resolve_device(args.device)
    torch_dtype = dtype_arg(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
    }
    if torch_dtype == "auto":
        model_kwargs["torch_dtype"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch_dtype

    if device_map == "auto":
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    if device_map is None:
        model.to(torch.device(effective_device))

    model.eval()
    return tokenizer, model, effective_device, device_map, torch_dtype


def get_input_device(model: torch.nn.Module) -> torch.device:
    try:
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb.weight.device
    except Exception:
        pass
    return next(model.parameters()).device


def is_unset(value: Any) -> bool:
    return value is None or value == ""


def parse_decimal(value: Any, field_name: str) -> Optional[Decimal]:
    if is_unset(value):
        return None
    if not isinstance(value, str):
        value = str(value)
    try:
        return Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise DataError(f"{field_name} is not a valid Decimal: {value!r}") from exc


def effective_ref_type(row: Dict[str, Any]) -> str:
    """Resolve reference type from canonical/Japanese keys, defaulting to range."""
    ref_type = row.get("ref_type")
    if is_unset(ref_type):
        ref_type = row.get("基準値type")
    return "r" if is_unset(ref_type) else str(ref_type)


def effective_bound(row: Dict[str, Any], canonical_key: str, japanese_key: str) -> Any:
    """Prefer generated string bounds (min/max), then fall back to workbook bounds."""
    value = row.get(canonical_key)
    if not is_unset(value):
        return value
    return row.get(japanese_key)


def apply_chat_template_if_needed(
    tokenizer,
    prompt: str,
    use_chat_template: bool,
    enable_thinking: bool = False,
) -> str:
    if not use_chat_template:
        return prompt

    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to apply chat template: {exc}") from exc


def shift_placeholder_spans_for_wrapped_prompt(
    prompt: str,
    model_input_text: str,
    placeholders: Dict[str, Any],
) -> Dict[str, Any]:
    """Shift prompt-relative character spans after a chat template wraps the prompt."""
    if not placeholders or model_input_text == prompt:
        return placeholders
    prompt_start = model_input_text.find(prompt)
    if prompt_start < 0:
        raise DataError(
            "Could not locate the original prompt inside chat-templated model input; "
            "cannot map placeholder spans safely."
        )
    shifted: Dict[str, Any] = {}
    for name, span in placeholders.items():
        if not isinstance(span, dict):
            raise DataError(f"Placeholder {name!r} must be an object.")
        start = span.get("start")
        end = span.get("end")
        if not isinstance(start, int) or not isinstance(end, int):
            raise DataError(f"Placeholder {name!r} must contain integer start/end.")
        shifted[name] = {**span, "start": start + prompt_start, "end": end + prompt_start}
    return shifted


def validate_label_variant_tokens(
    tokenizer,
    labels: List[str],
) -> Dict[str, Dict[str, int]]:
    token_ids: Dict[str, Dict[str, int]] = {}
    bad: List[str] = []

    for label in labels:
        variants = LABEL_VARIANTS[label]
        token_ids[label] = {}
        for candidate in variants:
            ids = tokenizer.encode(candidate, add_special_tokens=False)
            decoded = tokenizer.decode(ids)
            if len(ids) != 1:
                bad.append(
                    f"candidate={candidate!r}, n_tokens={len(ids)}, token_ids={ids}, decoded={decoded!r}"
                )
            else:
                token_ids[label][candidate] = ids[0]

    if bad:
        print(
            "ERROR: All label variants must tokenize to exactly one token. Invalid candidates:",
            file=sys.stderr,
        )
        for line in bad:
            print(f"  {line}", file=sys.stderr)
        sys.exit(2)

    return token_ids


def max_supported_length(model, tokenizer) -> Optional[int]:
    candidates: List[int] = []

    tokenizer_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tokenizer_max, int) and tokenizer_max < 10**12:
        candidates.append(tokenizer_max)

    config = getattr(model, "config", None)
    for attr in ("max_position_embeddings", "n_positions", "seq_length"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and value > 0:
            candidates.append(value)

    if not candidates:
        return None
    return min(candidates)


def tokenize_input(
    tokenizer,
    model,
    text: str,
    input_device: torch.device,
    placeholders: Optional[Dict[str, Any]] = None,
) -> Tuple[
    Dict[str, torch.Tensor],
    List[int],
    Dict[str, Dict[str, int]],
]:
    """
    Tokenize text once and return:

    1. Tensor inputs for model.generate()
    2. Token IDs as a Python list
    3. Placeholder character spans mapped to token spans
    """
    tokenizer_kwargs = {
        "return_tensors": "pt",
        "add_special_tokens": True,
    }

    if placeholders is not None:
        tokenizer_kwargs["return_offsets_mapping"] = True

    try:
        encoded = tokenizer(text, **tokenizer_kwargs)
    except Exception as exc:
        if placeholders is not None:
            raise DataError(
                "Tokenizer must support return_offsets_mapping "
                "to map placeholders."
            ) from exc
        raise

    input_ids = encoded["input_ids"]

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise DataError(
            "Expected tokenizer output for exactly one input text."
        )

    input_len = int(input_ids.shape[-1])

    max_len = max_supported_length(model, tokenizer)
    if max_len is not None and input_len > max_len:
        raise RuntimeError(
            f"Tokenized input length {input_len} exceeds "
            f"model/tokenizer maximum length {max_len}."
        )

    # PythonのトークンID列。CPUへ移してからlist化する。
    token_ids = [
        int(token_id)
        for token_id in input_ids[0].detach().cpu().tolist()
    ]

    token_placeholders: Dict[str, Dict[str, int]] = {}

    if placeholders is not None:
        offset_mapping = encoded.pop("offset_mapping", None)

        if offset_mapping is None:
            raise DataError("Tokenizer did not return offset_mapping.")

        if offset_mapping.ndim != 3 or offset_mapping.shape[0] != 1:
            raise DataError(
                "Expected offset_mapping for exactly one input text."
            )

        offsets = offset_mapping[0].detach().cpu().tolist()

        for name, span in placeholders.items():
            if not isinstance(span, dict):
                raise DataError(
                    f"Placeholder {name!r} must be an object."
                )

            start = span.get("start")
            end = span.get("end")

            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
                or not (0 <= start < end <= len(text))
            ):
                raise DataError(
                    f"Placeholder {name!r} has an invalid character span: "
                    f"start={start!r}, end={end!r}."
                )

            matching_tokens = [
                token_index
                for token_index, (token_start, token_end) in enumerate(offsets)
                if int(token_end) > start and int(token_start) < end
            ]

            if not matching_tokens:
                raise DataError(
                    f"Placeholder {name!r} does not overlap any input token."
                )

            token_placeholders[name] = {
                "start": matching_tokens[0],
                "end": matching_tokens[-1] + 1,
            }

    # offset_mappingは上でpop済みなので、generateには渡されない。
    inputs = {
        name: tensor.to(input_device)
        for name, tensor in encoded.items()
    }

    return inputs, token_ids, token_placeholders

def tensor_float(x: torch.Tensor) -> float:
    return float(x.detach().cpu().item())


def compute_vocab_ranks(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns rank tensor where ranks[token_id] is 1-based rank by descending logit.
    """
    order = torch.argsort(logits, descending=True)
    ranks = torch.empty_like(order, dtype=torch.long)
    ranks[order] = torch.arange(1, logits.numel() + 1, device=logits.device, dtype=torch.long)
    return ranks


def generate_text(
    tokenizer,
    model,
    inputs: Dict[str, torch.Tensor],
    max_new_token: int,
) -> str:
    generation_kwargs: Dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_token,
        "do_sample": False,
    }
    if tokenizer.eos_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

    #generated_ids = model.generate(**generation_kwargs)
    #input_len = int(inputs["input_ids"].shape[-1])
    #new_token_ids = generated_ids[0, input_len:]
    #return tokenizer.decode(new_token_ids, skip_special_tokens=True)
    generated_ids = model.generate(**generation_kwargs)
    input_len = int(inputs["input_ids"].shape[-1])

    new_token_ids_tensor = generated_ids[0, input_len:]
    new_token_ids = [
        int(token_id)
        for token_id in new_token_ids_tensor.detach().cpu().tolist()
    ]

    invalid_ids = [
        token_id
        for token_id in new_token_ids
        if token_id < 0 or token_id >= len(tokenizer)
    ]
    if invalid_ids:
        raise RuntimeError(
            f"Generated invalid token IDs: {invalid_ids[:20]}; "
            f"tokenizer size={len(tokenizer)}"
        )

    return tokenizer.decode(new_token_ids, skip_special_tokens=True)



def generate_raw_sequence(
    tokenizer,
    model,
    inputs: Dict[str, torch.Tensor],
    max_new_token: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
) -> Dict[str, Any]:
    """Sample once and preserve raw generated token IDs/text, including special tokens."""
    generation_kwargs: Dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_token,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0,
    }
    if tokenizer.eos_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

    generated_ids = model.generate(**generation_kwargs)
    input_len = int(inputs["input_ids"].shape[-1])
    new_token_ids_tensor = generated_ids[0, input_len:]
    new_token_ids = [int(x) for x in new_token_ids_tensor.detach().cpu().tolist()]

    return {
        "token_ids": new_token_ids,
        "tokens": tokenizer.convert_ids_to_tokens(new_token_ids),
        "text": tokenizer.decode(new_token_ids, skip_special_tokens=False),
        "text_skip_special_tokens": tokenizer.decode(new_token_ids, skip_special_tokens=True),
    }


def prediction_from_final_token(
    token_id: int,
    label_token_ids: Dict[str, Dict[str, int]],
    labels: List[str],
) -> str:
    """Map a generated token ID to a label through LABEL_VARIANTS token IDs."""
    matched_labels = [
        label
        for label in labels
        if token_id in label_token_ids[label].values()
    ]
    return matched_labels[0] if len(matched_labels) == 1 else "INVALID"


def evaluate_thinking_generations(
    tokenizer,
    model,
    inputs: Dict[str, torch.Tensor],
    max_new_token: int,
    answer_format: str,
    expected_label: str,
    label_token_ids: Dict[str, Dict[str, int]],
    labels: List[str],
    n: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> Dict[str, Any]:
    """Generate n raw sequences and score their generated final-answer tokens."""
    generations: List[Dict[str, Any]] = []
    prediction_counts = {label: 0 for label in labels}
    prediction_counts["INVALID"] = 0
    valid_prediction_count = 0
    correct_count = 0

    for generation_index in range(n):
        raw_generation = generate_raw_sequence(
            tokenizer=tokenizer,
            model=model,
            inputs=inputs,
            max_new_token=max_new_token,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        generation_record: Dict[str, Any] = {
            "generation_index": generation_index,
            "raw_generated_token_ids": raw_generation["token_ids"],
            "raw_generated_tokens": raw_generation["tokens"],
            "raw_generated_text": raw_generation["text"],
            "raw_generated_text_skip_special_tokens": raw_generation[
                "text_skip_special_tokens"
            ],
            "thinking_answer_format_detected": None,
            "thinking_text": None,
            "thinking_token_count": None,
            "final_answer": None,
            "final_answer_first_token_index": None,
            "final_answer_first_token_id": None,
            "final_answer_first_token_text": None,
            "prediction": "INVALID",
            "is_valid_prediction": False,
            "is_correct": False,
            "error": None,
        }

        try:
            parsed = locate_thinking_and_final_answer(
                tokenizer=tokenizer,
                generated_token_ids=raw_generation["token_ids"],
                answer_format=answer_format,
            )
            prediction = prediction_from_final_token(
                token_id=parsed["final_answer_first_token_id"],
                label_token_ids=label_token_ids,
                labels=labels,
            )
            is_valid = prediction != "INVALID"
            is_correct = prediction == expected_label

            generation_record.update(
                {
                    "thinking_answer_format_detected": parsed["detected_format"],
                    "thinking_text": parsed["thinking_text"],
                    "thinking_token_count": parsed["thinking_token_count"],
                    "final_answer": parsed["final_answer"],
                    "final_answer_first_token_index": parsed["final_answer_start"],
                    "final_answer_first_token_id": parsed[
                        "final_answer_first_token_id"
                    ],
                    "final_answer_first_token_text": parsed[
                        "final_answer_first_token_text"
                    ],
                    "prediction": prediction,
                    "is_valid_prediction": is_valid,
                    "is_correct": is_correct,
                }
            )
        except DataError as exc:
            generation_record["error"] = f"answer_parse_error: {exc}"

        prediction = generation_record["prediction"]
        prediction_counts[prediction] += 1
        valid_prediction_count += int(generation_record["is_valid_prediction"])
        correct_count += int(generation_record["is_correct"])
        generations.append(generation_record)

    return {
        "thinking_generation_n": n,
        "thinking_generations": generations,
        "thinking_valid_prediction_count": valid_prediction_count,
        "thinking_correct_count": correct_count,
        "thinking_accuracy": correct_count / n,
        "thinking_prediction_counts": prediction_counts,
    }


def find_last_subsequence(sequence: List[int], subsequence: List[int]) -> Optional[int]:
    """Return the start index of the last exact token subsequence match."""
    if not subsequence or len(subsequence) > len(sequence):
        return None
    for start in range(len(sequence) - len(subsequence), -1, -1):
        if sequence[start:start + len(subsequence)] == subsequence:
            return start
    return None


def marker_token_ids(tokenizer, marker: str) -> List[int]:
    ids = tokenizer.encode(marker, add_special_tokens=False)
    return [int(x) for x in ids]


def first_non_whitespace_token_index(
    tokenizer,
    token_ids: List[int],
    start: int,
) -> Optional[int]:
    """Skip generated whitespace tokens after the reasoning delimiter."""
    for index in range(start, len(token_ids)):
        piece = tokenizer.decode([token_ids[index]], skip_special_tokens=False)
        if piece.strip():
            return index
    return None


def locate_thinking_and_final_answer(
    tokenizer,
    generated_token_ids: List[int],
    answer_format: str,
) -> Dict[str, Any]:
    """Locate reasoning content and the first non-whitespace final-answer token.

    Qwen: final answer follows </think>. The opening <think> may already be
    supplied by the chat template and therefore may be absent from generated IDs.
    Gemma 4: final answer follows the closing thought-channel marker <channel|>.
    """
    format_specs = {
        "qwen": {
            "close": "</think>",
            "open_candidates": ["<think>\n", "<think>"],
        },
        "gemma": {
            "close": "<channel|>",
            "open_candidates": ["<|channel>thought\n", "<|channel>thought", "<|channel>"],
        },
    }

    formats_to_try = [answer_format] if answer_format != "auto" else ["qwen", "gemma"]
    matches: List[Tuple[int, str, List[int]]] = []
    for fmt in formats_to_try:
        close_ids = marker_token_ids(tokenizer, format_specs[fmt]["close"])
        close_start = find_last_subsequence(generated_token_ids, close_ids)
        if close_start is not None:
            matches.append((close_start, fmt, close_ids))

    if not matches:
        expected = ", ".join(format_specs[fmt]["close"] for fmt in formats_to_try)
        raise DataError(
            f"Could not locate thinking/final-answer boundary; expected one of: {expected}"
        )

    close_start, detected_format, close_ids = max(matches, key=lambda item: item[0])
    close_end = close_start + len(close_ids)

    thinking_start = 0
    for opening in format_specs[detected_format]["open_candidates"]:
        opening_ids = marker_token_ids(tokenizer, opening)
        opening_start = find_last_subsequence(generated_token_ids[:close_start], opening_ids)
        if opening_start is not None:
            thinking_start = opening_start + len(opening_ids)
            break

    answer_start = first_non_whitespace_token_index(
        tokenizer, generated_token_ids, close_end
    )
    if answer_start is None:
        raise DataError("Thinking boundary was found, but no final-answer token followed it.")

    thinking_ids = generated_token_ids[thinking_start:close_start]
    final_ids = generated_token_ids[answer_start:]

    return {
        "detected_format": detected_format,
        "thinking_start": thinking_start,
        "thinking_end": close_start,
        "boundary_start": close_start,
        "boundary_end": close_end,
        "final_answer_start": answer_start,
        "thinking_token_count": len(thinking_ids),
        "thinking_text": tokenizer.decode(thinking_ids, skip_special_tokens=True).strip(),
        "final_answer": tokenizer.decode(final_ids, skip_special_tokens=True).strip(),
        "final_answer_first_token_id": generated_token_ids[answer_start],
        "final_answer_first_token_text": tokenizer.decode(
            [generated_token_ids[answer_start]], skip_special_tokens=False
        ),
    }


def score_label_variants_from_logits(
    tokenizer,
    next_token_logits: torch.Tensor,
    label_token_ids: Dict[str, Dict[str, int]],
    labels: List[str],
) -> Dict[str, Any]:
    """Build the same per-label structure used by record['labels']."""
    log_probs = torch.log_softmax(next_token_logits, dim=-1)
    vocab_ranks = compute_vocab_ranks(next_token_logits)
    combined_scores: Dict[str, torch.Tensor] = {}
    labels_output: Dict[str, Any] = {}

    for label in labels:
        variant_entries: List[Dict[str, Any]] = []
        variant_logprobs: List[torch.Tensor] = []
        for variant_text in LABEL_VARIANTS[label]:
            token_id = label_token_ids[label][variant_text]
            variant_logprobs.append(log_probs[token_id])
            variant_entries.append(
                {
                    "text": variant_text,
                    "token_id": token_id,
                    "token_text": tokenizer.decode([token_id]),
                    "logit": tensor_float(next_token_logits[token_id]),
                    "logprob": tensor_float(log_probs[token_id]),
                    "vocab_rank": int(vocab_ranks[token_id].detach().cpu().item()),
                }
            )

        combined = torch.logsumexp(torch.stack(variant_logprobs), dim=0)
        combined_scores[label] = combined
        labels_output[label] = {
            "combined_logprob": tensor_float(combined),
            "label_rank": None,
            "variants": variant_entries,
        }

    sorted_labels = sorted(
        labels, key=lambda lab: tensor_float(combined_scores[lab]), reverse=True
    )
    for rank, label in enumerate(sorted_labels, start=1):
        labels_output[label]["label_rank"] = rank

    return labels_output


def score_labels_at_generated_position(
    tokenizer,
    model,
    inputs: Dict[str, torch.Tensor],
    generated_token_ids: List[int],
    target_generated_index: int,
    label_token_ids: Dict[str, Dict[str, int]],
    labels: List[str],
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Score LOW/IN/HIGH at the position of a generated final-answer token.

    The target token itself is excluded from the prefix. The returned logits are
    therefore the model distribution that predicts that first final-answer token.
    """
    if target_generated_index < 0 or target_generated_index >= len(generated_token_ids):
        raise DataError(f"Invalid generated target index: {target_generated_index}")

    input_ids = inputs["input_ids"]
    prefix_generated = torch.tensor(
        generated_token_ids[:target_generated_index],
        dtype=input_ids.dtype,
        device=input_ids.device,
    ).unsqueeze(0)
    prefix_ids = torch.cat([input_ids, prefix_generated], dim=-1)
    prefix_inputs: Dict[str, torch.Tensor] = {"input_ids": prefix_ids}
    prefix_inputs["attention_mask"] = torch.ones_like(prefix_ids)

    with torch.no_grad():
        outputs = model(**prefix_inputs)
        next_token_logits = outputs.logits[0, -1, :]

    labels_output = score_label_variants_from_logits(
        tokenizer=tokenizer,
        next_token_logits=next_token_logits,
        label_token_ids=label_token_ids,
        labels=labels,
    )
    return labels_output, next_token_logits


def top_k_tokens_from_logits(
    tokenizer,
    next_token_logits: torch.Tensor,
    top_k: int,
) -> List[Dict[str, Any]]:
    log_probs = torch.log_softmax(next_token_logits, dim=-1)
    k = min(top_k, int(next_token_logits.numel()))
    top_values, top_indices = torch.topk(next_token_logits, k=k, largest=True, sorted=True)
    output: List[Dict[str, Any]] = []
    for rank, (logit_value, token_id_tensor) in enumerate(
        zip(top_values, top_indices), start=1
    ):
        token_id = int(token_id_tensor.detach().cpu().item())
        output.append(
            {
                "rank": rank,
                "token_id": token_id,
                "token_text": tokenizer.decode([token_id]),
                "logit": tensor_float(logit_value),
                "logprob": tensor_float(log_probs[token_id]),
            }
        )
    return output


def generate_sampled_texts(
    tokenizer,
    model,
    inputs: Dict[str, torch.Tensor],
    max_new_token: int,
    temperature: float = 0.3,
    top_p: float = 0.95,
    n: int = 10,
) -> List[str]:
    """Generate n sampled continuations without changing greedy generation behavior."""
    if n <= 0:
        return []

    generation_kwargs: Dict[str, Any] = {
        **inputs,
        "max_new_tokens": max_new_token,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "num_return_sequences": n,
    }
    if tokenizer.eos_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

    generated_ids = model.generate(**generation_kwargs)
    input_len = int(inputs["input_ids"].shape[-1])
    sampled_texts: List[str] = []
    for sequence_ids in generated_ids:
        new_token_ids = sequence_ids[input_len:]
        sampled_texts.append(tokenizer.decode(new_token_ids, skip_special_tokens=True))
    return sampled_texts



def compute_continuation_logprob(
    model,
    tokenizer,
    prefix: str,
    continuation: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Compute log P(continuation | prefix) with teacher forcing.

    Only continuation tokens are scored. The prefix tokens are used as context but
    their log probabilities are not included in the returned score.
    """
    model.eval()
    input_device = device or get_input_device(model)

    full_text = prefix + continuation

    # This follows the script's existing special-token policy: tokenize normal
    # model inputs with add_special_tokens=True. We use len(prefix_ids) as the
    # boundary into full_ids. For BPE/SentencePiece tokenizers, prefix +
    # continuation can theoretically retokenize around the boundary, so this is
    # an approximation aligned with the requested compatibility-first behavior.
    prefix_inputs = tokenizer(prefix, return_tensors="pt", add_special_tokens=True)
    full_inputs = tokenizer(full_text, return_tensors="pt", add_special_tokens=True)

    prefix_len = int(prefix_inputs["input_ids"].shape[-1])
    full_len = int(full_inputs["input_ids"].shape[-1])
    num_tokens = full_len - prefix_len
    if num_tokens <= 0:
        raise RuntimeError(
            "Continuation produced no scoreable tokens. Check the prefix/continuation boundary."
        )

    max_len = max_supported_length(model, tokenizer)
    if max_len is not None and full_len > max_len:
        raise RuntimeError(
            f"Tokenized prefix+continuation length {full_len} exceeds model/tokenizer maximum length {max_len}."
        )

    full_inputs = {k: v.to(input_device) for k, v in full_inputs.items()}
    full_ids = full_inputs["input_ids"]

    with torch.no_grad():
        outputs = model(**full_inputs)
        logits = outputs.logits
        token_logprobs: List[float] = []
        total_logprob_tensor = torch.zeros((), device=logits.device, dtype=logits.dtype)

        for token_pos in range(prefix_len, full_len):
            # logits[:, i] predicts token i+1, so token at token_pos is scored
            # from logits at token_pos - 1.
            next_token_logprobs = torch.log_softmax(logits[0, token_pos - 1, :], dim=-1)
            token_id = full_ids[0, token_pos]
            token_logprob = next_token_logprobs[token_id]
            total_logprob_tensor = total_logprob_tensor + token_logprob
            token_logprobs.append(tensor_float(token_logprob))

    total_logprob = tensor_float(total_logprob_tensor)
    return {
        "total_logprob": total_logprob,
        "mean_logprob": total_logprob / num_tokens,
        "num_tokens": num_tokens,
        "token_logprobs": token_logprobs,
    }


def candidate_continuation_prediction(
    model,
    tokenizer,
    prefix: str,
    candidates: Dict[str, str],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    scores_by_label: Dict[str, Dict[str, Any]] = {}

    for label, continuation in candidates.items():
        scores_by_label[label] = compute_continuation_logprob(
            model=model,
            tokenizer=tokenizer,
            prefix=prefix,
            continuation=continuation,
            device=device,
        )

    sorted_sum = sorted(
        scores_by_label.items(),
        key=lambda item: item[1]["total_logprob"],
        reverse=True,
    )
    sorted_mean = sorted(
        scores_by_label.items(),
        key=lambda item: item[1]["mean_logprob"],
        reverse=True,
    )

    margin_sum = (
        sorted_sum[0][1]["total_logprob"] - sorted_sum[1][1]["total_logprob"]
        if len(sorted_sum) >= 2
        else None
    )
    margin_mean = (
        sorted_mean[0][1]["mean_logprob"] - sorted_mean[1][1]["mean_logprob"]
        if len(sorted_mean) >= 2
        else None
    )

    return {
        "scores_by_label": scores_by_label,
        "prediction_sum": sorted_sum[0][0],
        "prediction_mean": sorted_mean[0][0],
        "margin_sum": margin_sum,
        "margin_mean": margin_mean,
    }


def compute_logits_result(
    tokenizer,
    model,
    inputs,
    label_token_ids: Dict[str, Dict[str, int]],
    labels: List[str],
    top_k: int,
    max_new_token: int,
    run_sampling: bool = True,
    sampling_temperature: float = 0.3,
    sampling_top_p: float = 0.95,
    sampling_n: int = 10,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:

    with torch.no_grad():

        outputs = model(**inputs)
        # Logit/logprob/rank information remains based on the final token of the input.
        next_token_logits = outputs.logits[0, -1, :]

        generated_text = generate_text(
            tokenizer=tokenizer,
            model=model,
            inputs=inputs,
            max_new_token=max_new_token,
        )

        sampled_generated_texts = generate_sampled_texts(
            tokenizer=tokenizer,
            model=model,
            inputs=inputs,
            max_new_token=max_new_token,
            temperature=sampling_temperature,
            top_p=sampling_top_p,
            n=sampling_n,
        ) if run_sampling else []

    log_probs = torch.log_softmax(next_token_logits, dim=-1)
    vocab_ranks = compute_vocab_ranks(next_token_logits)

    k = min(top_k, int(next_token_logits.numel()))
    top_values, top_indices = torch.topk(next_token_logits, k=k, largest=True, sorted=True)

    top_k_output: List[Dict[str, Any]] = []
    for rank, (logit_value, token_id_tensor) in enumerate(zip(top_values, top_indices), start=1):
        token_id = int(token_id_tensor.detach().cpu().item())
        top_k_output.append(
            {
                "rank": rank,
                "token_id": token_id,
                "token_text": tokenizer.decode([token_id]),
                "logit": tensor_float(logit_value),
                "logprob": tensor_float(log_probs[token_id]),
            }
        )

    combined_scores: Dict[str, torch.Tensor] = {}
    labels_output: Dict[str, Any] = {}

    for label in labels:
        variant_entries: List[Dict[str, Any]] = []
        variant_logprobs: List[torch.Tensor] = []

        for variant_text in LABEL_VARIANTS[label]:
            token_id = label_token_ids[label][variant_text]
            variant_logprobs.append(log_probs[token_id])
            variant_entries.append(
                {
                    "text": variant_text,
                    "token_id": token_id,
                    "token_text": tokenizer.decode([token_id]),
                    "logit": tensor_float(next_token_logits[token_id]),
                    "logprob": tensor_float(log_probs[token_id]),
                    "vocab_rank": int(vocab_ranks[token_id].detach().cpu().item()),
                }
            )

        combined = torch.logsumexp(torch.stack(variant_logprobs), dim=0)
        combined_scores[label] = combined
        labels_output[label] = {
            "combined_logprob": tensor_float(combined),
            "label_rank": None,
            "variants": variant_entries,
        }

    sorted_labels = sorted(labels, key=lambda lab: tensor_float(combined_scores[lab]), reverse=True)
    for rank, label in enumerate(sorted_labels, start=1):
        labels_output[label]["label_rank"] = rank

    top_k_result = {
        "generated_text": generated_text,
        "tokens": top_k_output,
    }

    return top_k_result, labels_output, sampled_generated_texts


def base_output_record(
    source_line_index: int,
    data_index: Optional[int],
    row: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    row = row or {}

    return {
        "source_line_index": source_line_index,
        "data_index": data_index,
        "item_en": row.get("item_en"),
        "item_ja": row.get("item_ja"),
        "ref_type": effective_ref_type(row),
        "min": effective_bound(row, "min", "下限"),
        "max": effective_bound(row, "max", "上限"),
        "point": row.get("point"),
        "unit_en": row.get("unit_en"),
        "unit_ja": row.get("unit_ja"),
        "expected_label_input": row.get("expected_label"),
        "decimal_places": row.get("decimal_places"),
        "normalized_boundary_distance": row.get("normalized_boundary_distance"),
        "boundary_type": row.get("boundary_type"),
        "is_exact_boundary": row.get("is_exact_boundary"),
        "expected_label": None,
        "prompt_type": None,
        "prompt": None,
        "input_ids": None,
        "placeholders": None,
        "model_input_text": None,
        "thinking_enabled": None,
        "thinking_answer_format_requested": None,
        "thinking_answer_format_detected": None,
        "thinking_generation_n": None,
        "thinking_generations": [],
        "thinking_valid_prediction_count": None,
        "thinking_correct_count": None,
        "thinking_accuracy": None,
        "thinking_prediction_counts": None,
        "raw_generated_token_ids": None,
        "raw_generated_tokens": None,
        "raw_generated_text": None,
        "thinking_text": None,
        "thinking_token_count": None,
        "final_answer": None,
        "final_answer_first_token_index": None,
        "final_answer_first_token_id": None,
        "final_answer_first_token_text": None,
        "top_k": {
            "generated_text": None,
            "tokens": [],
        },
        "sampled_generated_texts": [],
        "sampling_parameters": None,
        "labels": None,
        "candidate_continuations": None,
        "candidate_continuation_scores": None,
        "candidate_continuation_prediction_sum": None,
        "candidate_continuation_prediction_mean": None,
        "candidate_continuation_margin_sum": None,
        "candidate_continuation_margin_mean": None,
        "error": None,
    }


def validate_measurement_shape(row: Dict[str, Any], labels: List[str]) -> None:
    """Validate one effective measurement row after parent/data merging."""
    if "point" not in row or is_unset(row.get("point")):
        raise DataError("Missing required measurement key: 'point'")

    ref_type = effective_ref_type(row)
    min_raw = effective_bound(row, "min", "下限")
    max_raw = effective_bound(row, "max", "上限")

    if ref_type == "r":
        if is_unset(min_raw) or is_unset(max_raw):
            raise DataError("Range rows require min/max or 下限/上限.")
    elif ref_type in {"l", "le"}:
        if is_unset(min_raw) == is_unset(max_raw):
            raise DataError(
                f"ref_type {ref_type!r} requires exactly one bound "
                "from min/max or 下限/上限."
            )
    else:
        raise DataError(f"Unsupported ref_type: {ref_type!r}")

    supplied_expected = row.get("expected_label")
    if not is_unset(supplied_expected) and supplied_expected not in labels:
        raise DataError(
            f"expected_label must be one of {labels}, got {supplied_expected!r}"
        )


def parse_prompt_record(value: Any) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
    """Return prompt type, prompt, placeholder spans, and measurement metadata."""
    if not isinstance(value, dict):
        raise DataError("JSONL line must be a JSON object.")
    prompt_type = value.get("type")
    prompt = value.get("prompt")
    placeholders = value.get("placeholders", {})
    row = value.get("record")
    if not isinstance(prompt_type, str) or not prompt_type:
        raise DataError("Prompt record requires a non-empty string 'type'.")
    if not isinstance(prompt, str):
        raise DataError("Prompt record requires a string 'prompt'.")
    if not isinstance(placeholders, dict):
        raise DataError("Prompt record 'placeholders' must be an object.")
    if not isinstance(row, dict):
        raise DataError("Prompt record requires an object 'record'.")
    return prompt_type, prompt, placeholders, row


def tokenize_prompt_and_placeholders(
    tokenizer,
    prompt: str,
    placeholders: Dict[str, Any],
) -> Tuple[List[int], Dict[str, Dict[str, int]]]:
    """Tokenize a prompt and convert half-open character spans to token spans."""
    try:
        encoded = tokenizer(
            prompt,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
    except Exception as exc:
        raise DataError(
            "Tokenizer must support return_offsets_mapping to map placeholders."
        ) from exc

    input_ids = encoded["input_ids"]
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        raise DataError("Tokenizer did not return offset_mapping.")
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    if offsets and isinstance(offsets[0], list) and offsets[0] and isinstance(offsets[0][0], tuple):
        offsets = offsets[0]

    token_ids = [int(token_id) for token_id in input_ids]
    token_placeholders: Dict[str, Dict[str, int]] = {}
    for name, span in placeholders.items():
        if not isinstance(span, dict):
            raise DataError(f"Placeholder {name!r} must be an object.")
        start = span.get("start")
        end = span.get("end")
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or not (0 <= start < end <= len(prompt))
        ):
            raise DataError(
                f"Placeholder {name!r} has an invalid character span: start={start!r}, end={end!r}."
            )

        matching_tokens = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if int(token_end) > start and int(token_start) < end
        ]
        if not matching_tokens:
            raise DataError(f"Placeholder {name!r} does not overlap any prompt token.")
        token_placeholders[name] = {
            "start": matching_tokens[0],
            "end": matching_tokens[-1] + 1,
        }

    return token_ids, token_placeholders


def write_jsonl_record(f, record: Dict[str, Any]) -> None:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    f.flush()


def iter_jsonl(path: Path) -> Iterable[Tuple[int, str]]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            yield idx, line


def save_metadata(
    path: Path,
    args: argparse.Namespace,
    effective_device: str,
    device_map: Optional[str],
    torch_dtype: Any,
    label_token_ids: Dict[str, Dict[str, int]],
    labels: List[str],
    candidate_continuations: Dict[str, str],
) -> None:
    if isinstance(torch_dtype, torch.dtype):
        dtype_repr = str(torch_dtype)
    else:
        dtype_repr = str(torch_dtype)

    metadata = {
        "model": args.model,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "device_setting": args.device,
        "effective_device": effective_device,
        "device_map": device_map,
        "dtype_setting": args.dtype,
        "effective_dtype": dtype_repr,
        "comparison_mode": args.comparison_mode,
        "labels": labels,
        "top_k": args.top_k,
        "max_new_token": args.max_new_token,
        "run_sampling": args.run_sampling,
        "sampling_temperature": args.sampling_temperature,
        "sampling_top_p": args.sampling_top_p,
        "sampling_n": args.sampling_n,
        "use_chat_template": args.use_chat_template,
        "enable_thinking": args.enable_thinking,
        "thinking_answer_format": args.thinking_answer_format,
        "thinking_generation_n": args.thinking_generation_n,
        "thinking_temperature": args.thinking_temperature,
        "thinking_top_p": args.thinking_top_p,
        "thinking_top_k": args.thinking_top_k,
        "run_candidate_continuation": args.run_candidate_continuation,
        "candidate_continuation_template": args.candidate_continuation_template,
        "candidate_continuations": candidate_continuations,
        "label_variant_token_ids": label_token_ids,
        "run_datetime_utc": datetime.now(timezone.utc).isoformat(),
        "input_file_path": str(Path(args.input)),
        "output_file_path": str(Path(args.output)),
    }

    path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()

    if args.top_k <= 0:
        print("ERROR: --top-k must be a positive integer.", file=sys.stderr)
        return 2

    if args.max_new_token <= 0:
        print("ERROR: --max-new-token must be a positive integer.", file=sys.stderr)
        return 2

    if args.sampling_temperature <= 0:
        print("ERROR: --sampling-temperature must be a positive number.", file=sys.stderr)
        return 2

    if not (0 < args.sampling_top_p <= 1):
        print("ERROR: --sampling-top-p must be in the range (0, 1].", file=sys.stderr)
        return 2

    if args.sampling_n <= 0:
        print("ERROR: --sampling-n must be a positive integer.", file=sys.stderr)
        return 2

    if args.thinking_generation_n <= 0:
        print("ERROR: --thinking-generation-n must be a positive integer.", file=sys.stderr)
        return 2

    if args.thinking_temperature <= 0:
        print("ERROR: --thinking-temperature must be a positive number.", file=sys.stderr)
        return 2

    if not (0 < args.thinking_top_p <= 1):
        print("ERROR: --thinking-top-p must be in the range (0, 1].", file=sys.stderr)
        return 2

    if args.thinking_top_k <= 0:
        print("ERROR: --thinking-top-k must be a positive integer.", file=sys.stderr)
        return 2

    if args.enable_thinking and not args.use_chat_template:
        print(
            "ERROR: --enable-thinking requires --use-chat-template so the model receives "
            "the model-specific thinking control tokens.",
            file=sys.stderr,
        )
        return 2

    labels = LABEL_SETS[args.comparison_mode]
    candidate_template_name = args.candidate_continuation_template
    if candidate_template_name == "default":
        candidate_template_name = "en_limit" if args.comparison_mode == "limit" else "en"
    candidate_continuations = CANDIDATE_CONTINUATION_TEMPLATES[candidate_template_name]
    if set(candidate_continuations) != set(labels):
        print(
            "ERROR: Candidate continuation template labels do not match "
            f"--comparison-mode {args.comparison_mode!r}: "
            f"expected {labels}, got {list(candidate_continuations)}.",
            file=sys.stderr,
        )
        return 2

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"ERROR: Input file does not exist: {input_path}", file=sys.stderr)
        return 2

    tokenizer, model, effective_device, device_map, torch_dtype = load_model_and_tokenizer(args)
    label_token_ids = validate_label_variant_tokens(tokenizer, labels)

    if args.metadata_output:
        save_metadata(
            Path(args.metadata_output),
            args=args,
            effective_device=effective_device,
            device_map=device_map,
            torch_dtype=torch_dtype,
            label_token_ids=label_token_ids,
            labels=labels,
            candidate_continuations=candidate_continuations,
        )

    with output_path.open("w", encoding="utf-8") as out_f:
        for source_line_index, line in tqdm(iter_jsonl(input_path), desc="Processing JSONL lines"):
            try:
                prompt_type, prompt, placeholders, row = parse_prompt_record(json.loads(line))
                validate_measurement_shape(row, labels)
                expected_label = row["expected_label"]
            except Exception as exc:
                record = base_output_record(source_line_index, None, None)
                record["error"] = f"row_error: {exc}"
                write_jsonl_record(out_f, record)
                continue

            record = base_output_record(source_line_index, None, row)
            record["expected_label"] = expected_label
            record["prompt_type"] = prompt_type
            record["prompt"] = prompt
            try:
                model_input_text = apply_chat_template_if_needed(
                    tokenizer,
                    prompt,
                    args.use_chat_template,
                    enable_thinking=args.enable_thinking,
                )
                record["model_input_text"] = model_input_text
                record["thinking_enabled"] = args.enable_thinking
                record["thinking_answer_format_requested"] = args.thinking_answer_format
                effective_placeholders = shift_placeholder_spans_for_wrapped_prompt(
                    prompt=prompt,
                    model_input_text=model_input_text,
                    placeholders=placeholders,
                )
                inputs, token_ids, token_placeholders = tokenize_input(
                    tokenizer=tokenizer,
                    model=model,
                    text=model_input_text,
                    input_device=get_input_device(model),
                    placeholders=effective_placeholders,
                )
                record["input_ids"] = token_ids
                record["placeholders"] = token_placeholders
                try:
                    if args.enable_thinking:
                        thinking_result = evaluate_thinking_generations(
                            tokenizer=tokenizer,
                            model=model,
                            inputs=inputs,
                            max_new_token=args.max_new_token,
                            answer_format=args.thinking_answer_format,
                            expected_label=expected_label,
                            label_token_ids=label_token_ids,
                            labels=labels,
                            n=args.thinking_generation_n,
                            temperature=args.thinking_temperature,
                            top_p=args.thinking_top_p,
                            top_k=args.thinking_top_k,
                        )
                        record.update(thinking_result)
                        record["sampling_parameters"] = {
                            "do_sample": True,
                            "temperature": args.thinking_temperature,
                            "top_p": args.thinking_top_p,
                            "top_k": args.thinking_top_k,
                            "n": args.thinking_generation_n,
                            "max_new_token": args.max_new_token,
                        }
                        record["labels"] = None
                        record["top_k"] = {
                            "generated_text": None,
                            "tokens": [],
                        }
                        record["sampled_generated_texts"] = []
                    else:
                        top_k_output, labels_output, sampled_generated_texts = compute_logits_result(
                            tokenizer=tokenizer,
                            model=model,
                            inputs=inputs,
                            label_token_ids=label_token_ids,
                            labels=labels,
                            top_k=args.top_k,
                            max_new_token=args.max_new_token,
                            run_sampling=args.run_sampling,
                            sampling_temperature=args.sampling_temperature,
                            sampling_top_p=args.sampling_top_p,
                            sampling_n=args.sampling_n,
                        )
                        record["top_k"] = top_k_output
                        record["sampled_generated_texts"] = sampled_generated_texts
                        record["sampling_parameters"] = {
                            "do_sample": True,
                            "temperature": args.sampling_temperature,
                            "top_p": args.sampling_top_p,
                            "n": args.sampling_n,
                            "max_new_token": args.max_new_token,
                        } if args.run_sampling else None
                        record["labels"] = labels_output
                    record["error"] = None

                    if args.run_candidate_continuation:
                        record["candidate_continuations"] = candidate_continuations
                        candidate_output = candidate_continuation_prediction(
                            model=model,
                            tokenizer=tokenizer,
                            prefix=model_input_text,
                            candidates=candidate_continuations,
                            device=get_input_device(model),
                        )
                        record["candidate_continuation_scores"] = candidate_output["scores_by_label"]
                        record["candidate_continuation_prediction_sum"] = candidate_output["prediction_sum"]
                        record["candidate_continuation_prediction_mean"] = candidate_output["prediction_mean"]
                        record["candidate_continuation_margin_sum"] = candidate_output["margin_sum"]
                        record["candidate_continuation_margin_mean"] = candidate_output["margin_mean"]
                except Exception as exc:
                    error_kind = (
                        "thinking_generation_error"
                        if args.enable_thinking
                        else "logits_error"
                    )
                    record["error"] = f"{error_kind}: {exc}"
                    traceback.print_exc()
            except Exception as exc:
                record["error"] = f"prompt_error: {exc}"

            write_jsonl_record(out_f, record)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
