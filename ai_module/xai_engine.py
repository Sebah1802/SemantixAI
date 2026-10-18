from typing import Dict, Any


class XAIEngine:
    """
    Produces evidence-based explanations from decompiled code,
    API calls, and caller context.

    Explanations distinguish observed operations from inferred purpose.
    """

    @staticmethod
    def _get_code(function_data: Dict[str, Any]) -> str:
        return (
            function_data.get("decompiled_code")
            or function_data.get("code")
            or ""
        )

    def generate_explanation(
        self,
        function_data: Dict[str, Any],
        prediction_result: Dict[str, Any],
        confidence_result: Dict[str, Any]
    ) -> Dict[str, Any]:

        predicted_name = prediction_result.get("predicted_name")
        status = prediction_result.get("prediction_status")

        if status != "predicted" or not predicted_name:
            return {
                "explanation": (
                    "No explanation is available because the "
                    "function-name prediction is unresolved."
                ),
                "observed_operations": [],
                "contextual_clues": []
            }

        code = self._get_code(function_data).lower()

        callees = [
            str(c).lower()
            for c in (
                function_data.get("callees")
                or function_data.get("calls")
                or []
            )
        ]

        callers = function_data.get("callers") or []

        strings = function_data.get("strings") or []

        observed_ops = []
        contextual_clues = []

        # Detect string comparisons.
        if any(
            api in callees
            for api in ("strcmp", "strncmp", "memcmp")
        ):
            observed_ops.append(
                "The function uses string or memory comparison APIs."
            )

        # Detect network-related calls.
        if any(
            api in callees
            for api in ("socket", "connect", "send", "recv")
        ):
            observed_ops.append(
                "The function uses APIs associated with network "
                "socket operations."
            )

        # Detect memory-management operations.
        if any(
            api in callees
            for api in ("malloc", "calloc", "free", "memcpy", "memset")
        ):
            observed_ops.append(
                "The function uses memory-management or memory "
                "manipulation APIs."
            )

        # Detect repeated XOR operations.
        if "^=" in code or "^" in code:
            observed_ops.append(
                "The decompiled code contains XOR operations."
            )

        # Detect loops.
        if "for (" in code or "while (" in code:
            observed_ops.append(
                "The decompiled code contains a loop."
            )

        # Include available context without treating it as proof.
        if callers:
            contextual_clues.append(
                "Available callers: "
                + ", ".join(str(c) for c in callers[:3])
            )

        if strings:
            contextual_clues.append(
                "Available string literals: "
                + ", ".join(repr(s) for s in strings[:3])
            )

        uncertainties = (
            confidence_result.get("uncertainty_notes") or []
        )

        explanation_parts = [
            f"The model predicted '{predicted_name}'."
        ]

        if observed_ops:
            explanation_parts.append(
                "Observed code evidence: "
                + " ".join(observed_ops)
            )
        else:
            explanation_parts.append(
                "No recognized operation patterns were identified "
                "by the current XAI rules."
            )

        if callees:
            explanation_parts.append(
                "Available callees: "
                + ", ".join(callees[:5])
                + "."
            )

        if contextual_clues:
            explanation_parts.append(
                "Context: " + "; ".join(contextual_clues) + "."
            )

        explanation_parts.append(
            "These observations support interpretation of the "
            "function but do not independently prove that the "
            "predicted name is correct."
        )

        return {
            "explanation": " ".join(explanation_parts),
            "observed_operations": observed_ops,
            "contextual_clues": contextual_clues,
            "uncertainty_notes": uncertainties
        }