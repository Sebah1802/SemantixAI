import re
from typing import Dict, Any, List, Set

from ai_module.confidence_engine import SEMANTIC_CONCEPT_MAP


class XAIEngine:
    """
    Explainable AI (XAI) Engine for SEMANTIX AI.

    Generates:
      - Observed code evidence (APIs, strings, control flow, bitwise/memory operations)
      - Contextual clues (caller/callee relationships)
      - Contrastive explanations for why alternative candidates were less supported
      - Missing or contradictory evidence notes
      - Clear human-readable summary grounded strictly in observable artifacts
    """

    DOMAIN_ALTERNATIVE_REASONS: Dict[str, Dict[str, Any]] = {
        "encrypt": {
            "markers": {"^", "^=", "aes", "rc4", "des", "crypt", "cipher", "xor", "enc"},
            "missing_reason": "no identifiable encryption or bitwise cipher operation is visible in the decompiled code",
        },
        "decrypt": {
            "markers": {"^", "^=", "aes", "rc4", "des", "crypt", "cipher", "xor", "dec"},
            "missing_reason": "no identifiable decryption or bitwise cipher operation is visible in the decompiled code",
        },
        "username": {
            "markers": {"user", "username", "admin", "login", "account"},
            "missing_reason": "no clear username-specific variable, string literal, or operation is visible",
        },
        "password": {
            "markers": {"pass", "password", "pwd", "secret", "cred"},
            "missing_reason": "no explicit password-specific variable or string literal is visible",
        },
        "connect": {
            "markers": {"socket", "connect", "sockaddr", "inet", "port", "ip", "host"},
            "missing_reason": "no network socket creation or connection APIs are present",
        },
        "send": {
            "markers": {"send", "sendto", "write", "socket"},
            "missing_reason": "no outbound network transmission APIs (such as send or sendto) are called",
        },
        "receive": {
            "markers": {"recv", "recvfrom", "read", "socket"},
            "missing_reason": "no inbound network receive APIs (such as recv or recvfrom) are called",
        },
        "recv": {
            "markers": {"recv", "recvfrom", "read", "socket"},
            "missing_reason": "no inbound network receive APIs (such as recv or recvfrom) are called",
        },
        "file": {
            "markers": {"fopen", "fread", "fwrite", "fclose", "open", "read", "write", "close", "file"},
            "missing_reason": "no file-handling APIs (such as fopen, fread, or fwrite) are visible",
        },
        "allocate": {
            "markers": {"malloc", "calloc", "realloc", "virtualalloc", "heapalloc"},
            "missing_reason": "no dynamic memory allocation APIs (such as malloc or calloc) are called",
        },
        "free": {
            "markers": {"free", "heapfree", "virtualfree"},
            "missing_reason": "no memory deallocation APIs (such as free) are called",
        },
        "compare": {
            "markers": {"strcmp", "strncmp", "memcmp", "wcscmp", "strcasecmp"},
            "missing_reason": "no string or memory comparison APIs are visible",
        },
    }

    @staticmethod
    def _get_code(function_data: Dict[str, Any]) -> str:
        return (
            function_data.get("decompiled_code")
            or function_data.get("code")
            or ""
        )

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        return set(re.findall(r"[a-zA-Z]+", text.lower()))

    def _extract_observed_operations(
        self,
        code: str,
        callees: List[str],
        strings: List[str]
    ) -> List[str]:
        code_lower = code.lower()
        callees_lower = [c.lower() for c in callees]
        observations: List[str] = []

        # 1. String or memory comparison
        cmp_apis = [api for api in ("strcmp", "strncmp", "memcmp", "strcasecmp") if api in callees_lower]
        if cmp_apis:
            observations.append(
                f"The function calls comparison API(s) ({', '.join(cmp_apis)}) to compare buffer or string values."
            )

        # 2. String length / inspection
        if "strlen" in callees_lower or "wcslen" in callees_lower:
            observations.append(
                "The function checks string length (strlen/wcslen) before or during processing."
            )

        # 3. Network socket operations
        net_apis = [
            api for api in ("socket", "connect", "bind", "listen", "accept", "send", "sendto", "recv", "recvfrom")
            if api in callees_lower
        ]
        if net_apis:
            observations.append(
                f"The function invokes network socket API(s) ({', '.join(net_apis)})."
            )

        # 4. Memory allocation / manipulation
        mem_apis = [
            api for api in ("malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset")
            if api in callees_lower
        ]
        if mem_apis:
            observations.append(
                f"The function performs memory management or initialization using {', '.join(mem_apis)}."
            )

        # 5. File I/O operations
        file_apis = [
            api for api in ("fopen", "fread", "fwrite", "fclose", "open", "read", "write", "close")
            if api in callees_lower
        ]
        if file_apis:
            observations.append(
                f"The function performs file or stream I/O using {', '.join(file_apis)}."
            )

        # 6. Bitwise XOR / transformation
        if "^=" in code_lower or re.search(r"\b\w+\s*\^\s*\w+", code_lower):
            observations.append(
                "The decompiled code performs bitwise XOR (^) operations, commonly seen in encoding, obfuscation, or stream ciphers."
            )

        # 7. Loops
        if "for (" in code_lower or "while (" in code_lower:
            observations.append(
                "The decompiled code contains an iterative loop (for/while) processing elements sequentially."
            )

        # 8. Conditional validation / error return patterns
        if re.search(r"return\s+-1\b", code_lower) or re.search(r"return\s+0\b", code_lower):
            observations.append(
                "The function uses conditional status return values (such as 0 or -1) indicating success/failure checks."
            )

        # 9. String literals
        if strings:
            observations.append(
                f"Referenced string literal(s) detected: {', '.join(repr(s) for s in strings[:4])}."
            )

        return observations

    def _explain_alternative_candidate(
        self,
        alt_name: str,
        alt_score: float,
        top_name: str,
        top_score: float,
        code: str,
        callees: List[str],
        strings: List[str]
    ) -> str:
        """
        Generate a grounded contrastive explanation explaining why `alt_name` is
        less supported than `top_name` without claiming `alt_name` is impossible.
        """
        code_lower = code.lower()
        evidence_tokens = (
            self._tokens(code)
            | self._tokens(" ".join(callees))
            | self._tokens(" ".join(strings))
        )
        alt_tokens = self._tokens(alt_name) - {"function", "func", "data", "process", "handle"}
        top_tokens = self._tokens(top_name) - {"function", "func", "data", "process", "handle"}

        # Tokens unique to the alternative candidate (not in the selected prediction)
        unique_alt_tokens = sorted(alt_tokens - top_tokens)
        reasons: List[str] = []

        for tok in unique_alt_tokens:
            if tok in self.DOMAIN_ALTERNATIVE_REASONS:
                rule = self.DOMAIN_ALTERNATIVE_REASONS[tok]
                markers = rule["markers"]
                has_marker = bool(markers & evidence_tokens) or any(
                    op in code_lower for op in markers if not op.isalpha()
                )
                if not has_marker:
                    reasons.append(rule["missing_reason"])
            else:
                expanded = SEMANTIC_CONCEPT_MAP.get(tok, {tok})
                if not (expanded & evidence_tokens):
                    reasons.append(f"no clear '{tok}'-related operation or API is visible in the available code")

        score_diff = top_score - alt_score
        if reasons:
            reason_text = "; ".join(dict.fromkeys(reasons))
            return (
                f"'{alt_name}' was not selected because {reason_text}, "
                f"making it less supported than '{top_name}' (model score gap: -{score_diff:.3f})."
            )

        return (
            f"'{alt_name}' is semantically plausible given the code, but it received lower sequence "
            f"support than '{top_name}' (model score gap: -{score_diff:.3f}) and has less direct alignment "
            f"with the observed APIs and identifiers."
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
                "selected_prediction": None,
                "confidence_score": None,
                "confidence_category": "unresolved",
                "observed_operations": [],
                "relevant_apis": function_data.get("callees") or [],
                "relevant_strings": function_data.get("strings") or [],
                "contextual_clues": [],
                "alternative_predictions": [],
                "contrastive_explanations": [],
                "missing_or_contradictory_evidence": confidence_result.get(
                    "missing_or_contradictory_evidence",
                    ["Insufficient or ambiguous code evidence to resolve a valid function name."]
                ),
                "uncertainty_notes": confidence_result.get("uncertainty_notes", []),
                "explanation": (
                    "No function name was selected because the prediction is unresolved. "
                    "The available decompiled code or context did not yield a valid, non-generic candidate."
                ),
            }

        code = self._get_code(function_data)
        callees = [
            str(c) for c in (
                function_data.get("callees")
                or function_data.get("calls")
                or []
            )
        ]
        callers = [str(c) for c in (function_data.get("callers") or [])]
        strings = [str(s) for s in (function_data.get("strings") or [])]

        observed_ops = self._extract_observed_operations(code, callees, strings)

        contextual_clues: List[str] = []
        if callers:
            contextual_clues.append(f"Called by: {', '.join(callers[:5])}")
        if callees:
            contextual_clues.append(f"Calls APIs/functions: {', '.join(callees[:5])}")
        if strings:
            contextual_clues.append(f"String literals: {', '.join(repr(s) for s in strings[:5])}")

        candidates = prediction_result.get("candidates") or []
        top_score = float(candidates[0][1]) if candidates else 0.0

        alternative_predictions: List[str] = []
        contrastive_explanations: List[str] = []

        for alt_name, alt_score in candidates[1:4]:
            alternative_predictions.append(alt_name)
            contrastive_explanations.append(
                self._explain_alternative_candidate(
                    alt_name=alt_name,
                    alt_score=float(alt_score),
                    top_name=predicted_name,
                    top_score=top_score,
                    code=code,
                    callees=callees,
                    strings=strings,
                )
            )

        missing_or_contradictory = confidence_result.get("missing_or_contradictory_evidence") or []
        uncertainties = confidence_result.get("uncertainty_notes") or []
        conf_score = confidence_result.get("confidence_score")
        conf_cat = confidence_result.get("confidence_category")

        # Build clear, human-readable narrative
        narrative_parts: List[str] = [
            f"Selected prediction: '{predicted_name}' (Confidence: {conf_score}/100 - {str(conf_cat).capitalize()})."
        ]

        if observed_ops:
            narrative_parts.append("Supporting code evidence: " + " ".join(observed_ops))
        else:
            narrative_parts.append(
                "Supporting code evidence: No specific standard library pattern was matched by static rules; "
                "prediction relies primarily on structural token patterns."
            )

        if contextual_clues:
            narrative_parts.append("Context: " + "; ".join(contextual_clues) + ".")

        if contrastive_explanations:
            narrative_parts.append(
                "Why alternatives were less supported: " + " ".join(contrastive_explanations)
            )

        if missing_or_contradictory:
            narrative_parts.append(
                "Missing or limiting evidence: " + " ".join(missing_or_contradictory)
            )

        narrative_parts.append(
            "Uncertainty note: This name is an AI-generated interpretation supported by observable evidence, "
            "not proof of the original source symbol."
        )

        return {
            "selected_prediction": predicted_name,
            "confidence_score": conf_score,
            "confidence_category": conf_cat,
            "observed_operations": observed_ops,
            "relevant_apis": callees,
            "relevant_strings": strings,
            "contextual_clues": contextual_clues,
            "alternative_predictions": alternative_predictions,
            "contrastive_explanations": contrastive_explanations,
            "missing_or_contradictory_evidence": missing_or_contradictory,
            "uncertainty_notes": uncertainties,
            "explanation": " ".join(narrative_parts),
        }