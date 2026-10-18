import re
from typing import Dict, Any, List, Tuple

from ai_module.prompt_generator import generate_semantic_prompt
from ai_module.llm_predictor import CodeT5Predictor


OBFUSCATED_PATTERNS = [
    r"^sub_[0-9a-fA-F]+$",
    r"^FUN_[0-9a-fA-F]+$",
    r"^func_[0-9a-fA-F]+$",
    r"^\d+$",
]

GENERIC_PLACEHOLDERS = {
    "unknown",
    "undefined",
    "null",
    "none",
    "process_data",
    "do_something",
    "dummy_function",
    "test",
}


def clean_function_name(candidate: str) -> str:
    """Normalize a candidate without inventing a replacement name."""

    if not isinstance(candidate, str):
        return ""

    name = candidate.strip().lower()

    # Remove surrounding quotation marks and common code formatting.
    name = name.strip("`'\"")

    # Normalize spaces and hyphens.
    name = re.sub(r"[\s\-]+", "_", name)

    # Remove surrounding punctuation, not meaningful identifier content.
    name = re.sub(r"^[^a-zA-Z_]+|[^a-zA-Z0-9_]+$", "", name)

    # Collapse repeated underscores.
    name = re.sub(r"_+", "_", name).strip("_")

    return name


def is_valid_function_name(candidate: str) -> bool:
    """Reject malformed, generic, or obfuscated function names."""

    if not candidate or not isinstance(candidate, str):
        return False

    name = candidate.strip()

    if len(name) < 2 or len(name) > 100:
        return False

    if name.lower() in GENERIC_PLACEHOLDERS:
        return False

    for pattern in OBFUSCATED_PATTERNS:
        if re.fullmatch(pattern, name, re.IGNORECASE):
            return False

    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
        return False

    return True


class FunctionNamePredictor:

    def __init__(
        self,
        model_path: str = "./models/semantix_codet5"
    ):
        self.llm = CodeT5Predictor.get_instance(model_path)

    def predict_function_name(
        self,
        function_data: Dict[str, Any]
    ) -> Dict[str, Any]:

        prompt = generate_semantic_prompt(function_data)

        if not prompt:
            return {
                "predicted_name": None,
                "prediction_status": "unresolved",
                "candidates": [],
                "prompt_used": "",
            }

        raw_candidates = self.llm.predict_candidates(
            prompt,
            num_candidates=5,
        )

        valid_candidates: List[Tuple[str, float]] = []
        seen_names = set()

        for raw_name, score in raw_candidates:

            cleaned_name = clean_function_name(raw_name)

            if not is_valid_function_name(cleaned_name):
                continue

            # Remove duplicate candidates.
            if cleaned_name in seen_names:
                continue

            seen_names.add(cleaned_name)

            valid_candidates.append(
                (cleaned_name, float(score))
            )

        if not valid_candidates:
            return {
                "predicted_name": None,
                "prediction_status": "unresolved",
                "candidates": [],
                "prompt_used": prompt,
            }

        # Rank candidates by their generation scores.
        # This ranks model preferences; it does not establish correctness.
        valid_candidates.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        top_prediction = valid_candidates[0][0]

        return {
            "predicted_name": top_prediction,
            "prediction_status": "predicted",
            "candidates": valid_candidates,
            "prompt_used": prompt,
        }