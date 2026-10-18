import re
from typing import Dict, Any


class ConfidenceEngine:
    """Evidence-based heuristic confidence scoring."""

    @staticmethod
    def _tokens(text: str) -> set:
        return set(re.findall(r"[a-zA-Z]+", text.lower()))

    def calculate_confidence(
        self,
        function_data: Dict[str, Any],
        prediction_result: Dict[str, Any]
    ) -> Dict[str, Any]:

        name = (
            prediction_result.get("predicted_name") or ""
        ).strip().lower()

        if (
            prediction_result.get("prediction_status") != "predicted"
            or not name
        ):
            return {
                "confidence_score": None,
                "confidence_category": "unresolved",
                "supporting_evidence": [],
                "uncertainty_notes": [
                    "No valid function-name prediction is available."
                ]
            }

        code = (
            function_data.get("decompiled_code")
            or function_data.get("code")
            or ""
        )

        callees = (
            function_data.get("callees")
            or function_data.get("calls")
            or []
        )

        callers = function_data.get("callers") or []

        score = 20.0
        evidence = []
        uncertainty = []

        if len(code.strip()) >= 40:
            score += 20
            evidence.append("Sufficient decompiled code is available.")
        else:
            uncertainty.append("Code is missing or too short.")

        code_tokens = self._tokens(code)
        name_tokens = self._tokens(name)
        generic = {
            "function", "process", "handle", "data",
            "value", "result", "operation"
        }

        meaningful_tokens = name_tokens - generic
        matched_tokens = meaningful_tokens & code_tokens

        if meaningful_tokens and matched_tokens:
            score += min(
                20,
                10 * len(matched_tokens) / len(meaningful_tokens)
            )
            evidence.append(
                "Function-name tokens occur in the code: "
                + ", ".join(sorted(matched_tokens))
            )
        else:
            uncertainty.append(
                "No direct function-name token match was found in the code."
            )

        callee_tokens = self._tokens(" ".join(map(str, callees)))

        api_matches = meaningful_tokens & callee_tokens

        if api_matches:
            score += min(20, 10 * len(api_matches))
            evidence.append(
                "Function-name tokens match available callees: "
                + ", ".join(sorted(api_matches))
            )
        elif callees:
            evidence.append(
                "Callee/API information is available, but direct name overlap "
                "was not found."
            )
        else:
            uncertainty.append("No callee/API information is available.")

        if callers:
            score += 10
            evidence.append("Caller context is available.")
        else:
            uncertainty.append("Caller context is unavailable.")

        candidates = prediction_result.get("candidates") or []

        if len(candidates) >= 2:
            first_score = candidates[0][1]
            second_score = candidates[1][1]

            if first_score > second_score:
                evidence.append(
                    "The model ranks this candidate above its next candidate."
                )
            else:
                uncertainty.append(
                    "The top candidate is not clearly separated from "
                    "the next candidate."
                )

        score = round(min(score, 100.0), 1)

        if score >= 70:
            category = "high"
        elif score >= 45:
            category = "moderate"
        else:
            category = "low"

        uncertainty.append(
            "This is a heuristic score, not a calibrated probability "
            "of correctness."
        )

        return {
            "confidence_score": score,
            "confidence_category": category,
            "supporting_evidence": evidence,
            "uncertainty_notes": uncertainty
        }