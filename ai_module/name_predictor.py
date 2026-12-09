import re
from typing import Dict, Any, List, Tuple

from ai_module.prompt_generator import generate_semantic_prompt
from ai_module.llm_predictor import CodeT5Predictor, DEFAULT_MODEL_PATH

OBFUSCATED_PATTERNS = [
    r"^sub_[0-9a-fA-F]+$",
    r"^FUN_[0-9a-fA-F]+$",
    r"^func_[0-9a-fA-F]+$",
    r"^target_func$",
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
    "function",
    "func",
}

C_TYPE_PREFIXES = r"^(?:void|int|char|bool|long|short|float|double|size_t|uint\d+_t|int\d+_t)\s*\*?\s+"


def clean_function_name(candidate: str) -> str:
    """Normalize a candidate function identifier without inventing a replacement name."""
    if not isinstance(candidate, str):
        return ""

    name = candidate.strip()

    # Strip accidental C return type prefixes (e.g., 'int verify_password' -> 'verify_password')
    name = re.sub(C_TYPE_PREFIXES, "", name, flags=re.IGNORECASE)

    # Strip trailing parentheses if model outputs 'verify_password()'
    name = re.sub(r"\(.*\)$", "", name).strip()

    name = name.lower().strip("`'\"")
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"^[^a-zA-Z_]+|[^a-zA-Z0-9_]+$", "", name)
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

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.llm = CodeT5Predictor.get_instance(model_path)

    def predict_function_name(self, function_data: Dict[str, Any]) -> Dict[str, Any]:
        prompt = generate_semantic_prompt(function_data)

        if not prompt:
            return {
                "predicted_name": None,
                "prediction_status": "unresolved",
                "candidates": [],
                "rejected_candidates": [],
                "prompt_used": "",
                "model_source": self.llm.model_source,
            }

        raw_candidates = self.llm.predict_candidates(
            prompt,
            num_candidates=5,
        )

        valid_candidates: List[Tuple[str, float]] = []
        rejected_candidates: List[str] = []
        seen_names = set()

        for raw_name, score in raw_candidates:
            cleaned_name = clean_function_name(raw_name)

            if not is_valid_function_name(cleaned_name):
                if raw_name.strip():
                    rejected_candidates.append(raw_name.strip())
                continue

            if cleaned_name in seen_names:
                continue

            seen_names.add(cleaned_name)
            valid_candidates.append((cleaned_name, round(float(score), 4)))

        if not valid_candidates:
            return {
                "predicted_name": None,
                "prediction_status": "unresolved",
                "candidates": [],
                "rejected_candidates": rejected_candidates,
                "prompt_used": prompt,
                "model_source": self.llm.model_source,
            }

        # Rank candidates by mean token log-likelihood score
        valid_candidates.sort(key=lambda item: item[1], reverse=True)
        top_prediction = valid_candidates[0][0]

        return {
            "predicted_name": top_prediction,
            "prediction_status": "predicted",
            "candidates": valid_candidates,
            "rejected_candidates": rejected_candidates,
            "prompt_used": prompt,
            "model_source": self.llm.model_source,
        }