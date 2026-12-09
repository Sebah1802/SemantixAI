import re
from typing import Dict, Any, Set, List


SEMANTIC_CONCEPT_MAP: Dict[str, Set[str]] = {
    "verify": {"strcmp", "strncmp", "memcmp", "check", "valid", "auth", "token", "password", "pass"},
    "validate": {"strcmp", "strncmp", "memcmp", "check", "verify", "auth", "token", "input", "strlen"},
    "check": {"strcmp", "strncmp", "memcmp", "valid", "verify", "access"},
    "authenticate": {"strcmp", "strncmp", "password", "user", "username", "token", "login", "auth", "cred"},
    "password": {"strcmp", "strncmp", "pass", "pwd", "secret", "auth", "hash"},
    "compare": {"strcmp", "strncmp", "memcmp", "wcscmp", "strcasecmp"},
    "connect": {"socket", "connect", "sockaddr", "addr", "ip", "port", "host", "inet", "htons"},
    "socket": {"socket", "connect", "bind", "listen", "accept", "send", "recv"},
    "send": {"send", "sendto", "write", "socket", "sock", "buf", "buffer", "packet"},
    "recv": {"recv", "recvfrom", "read", "socket", "sock", "buf", "buffer", "packet"},
    "receive": {"recv", "recvfrom", "read", "socket", "sock", "buf", "buffer", "packet"},
    "encrypt": {"xor", "aes", "rc4", "des", "rsa", "crypt", "cipher", "key", "secret", "enc"},
    "decrypt": {"xor", "aes", "rc4", "des", "rsa", "crypt", "cipher", "key", "secret", "dec"},
    "xor": {"xor", "key", "enc", "dec", "payload"},
    "allocate": {"malloc", "calloc", "realloc", "alloc", "heap", "virtualalloc", "size"},
    "alloc": {"malloc", "calloc", "realloc", "alloc", "heap", "virtualalloc", "size"},
    "free": {"free", "dealloc", "release", "heapfree", "virtualfree", "close"},
    "init": {"memset", "bzero", "zero", "init", "setup", "create", "new"},
    "initialize": {"memset", "bzero", "zero", "init", "setup", "create", "new"},
    "copy": {"memcpy", "memmove", "strcpy", "strncpy", "strdup"},
    "open": {"fopen", "open", "createfile", "file", "path", "filename"},
    "read": {"fread", "read", "fgets", "fscanf", "readfile", "file", "buf", "buffer"},
    "write": {"fwrite", "write", "fputs", "fprintf", "writefile", "file", "buf", "buffer"},
    "close": {"fclose", "close", "closesocket", "closehandle", "file"},
    "file": {"fopen", "fread", "fwrite", "fclose", "open", "read", "write", "close", "file", "filename"},
    "calculate": {"sum", "avg", "average", "count", "total", "math", "add", "sub", "mul", "div"},
}

DOMAIN_EVIDENCE_REQUIREMENTS: Dict[str, Set[str]] = {
    "verify": {"strcmp", "strncmp", "memcmp", "strcasecmp", "=="},
    "validate": {"strcmp", "strncmp", "memcmp", "strlen", "=="},
    "authenticate": {"strcmp", "strncmp", "memcmp", "password", "token", "login", "=="},
    "encrypt": {"^", "^=", "aes", "rc4", "des", "crypt", "cipher", "key", "secret", "enc"},
    "decrypt": {"^", "^=", "aes", "rc4", "des", "crypt", "cipher", "key", "secret", "dec"},
    "connect": {"socket", "connect", "sockaddr", "inet", "htons", "port", "ip", "host"},
    "socket": {"socket", "connect", "bind", "listen", "accept", "send", "recv"},
    "send": {"send", "sendto", "write", "socket", "sock"},
    "receive": {"recv", "recvfrom", "read", "socket", "sock"},
    "recv": {"recv", "recvfrom", "read", "socket", "sock"},
    "file": {"fopen", "fread", "fwrite", "fclose", "open", "read", "write", "close", "createfile", "readfile", "writefile"},
    "allocate": {"malloc", "calloc", "realloc", "virtualalloc", "heapalloc", "new"},
    "alloc": {"malloc", "calloc", "realloc", "virtualalloc", "heapalloc", "new"},
}


class ConfidenceEngine:
    """
    Evidence-based heuristic confidence scoring engine aligned with Formula (3.1):
        C = min(100, 20 + S_c + S_n + S_a + S_r)
    """

    GENERIC_TOKENS = {
        "function", "func", "process", "handle", "data",
        "value", "values", "result", "operation", "helper", "util"
    }

    @staticmethod
    def _tokens(text: str) -> Set[str]:
        return set(re.findall(r"[a-zA-Z]+", text.lower()))

    def _expand_semantic_tokens(self, tokens: Set[str]) -> Set[str]:
        expanded = set(tokens)
        for tok in tokens:
            if tok in SEMANTIC_CONCEPT_MAP:
                expanded.update(SEMANTIC_CONCEPT_MAP[tok])
        return expanded

    def _check_contradictions(
        self,
        meaningful_name_tokens: Set[str],
        code_lower: str,
        code_and_api_tokens: Set[str]
    ) -> List[str]:
        contradictions: List[str] = []

        # Contradiction 1: Verification/check name on a void function with no comparison/return value
        if meaningful_name_tokens & {"verify", "validate", "authenticate", "check"}:
            if re.match(r"^\s*void\b", code_lower) and "return " not in code_lower:
                contradictions.append(
                    "Function has a 'void' return type and returns no status value, which contradicts a verification/validation role."
                )

        # Contradiction 2: Domain-specific claim lacking expected code/API markers
        for tok in sorted(meaningful_name_tokens):
            if tok in DOMAIN_EVIDENCE_REQUIREMENTS:
                required_markers = DOMAIN_EVIDENCE_REQUIREMENTS[tok]
                has_token_marker = bool(required_markers & code_and_api_tokens)
                has_operator_marker = any(
                    op in code_lower for op in required_markers if not op.isalpha()
                )
                if not has_token_marker and not has_operator_marker:
                    contradictions.append(
                        f"Predicted term '{tok}' lacks supporting code operations or APIs "
                        f"(expected indicators such as {', '.join(sorted(list(required_markers))[:4])})."
                    )
        return contradictions

    def calculate_confidence(
        self,
        function_data: Dict[str, Any],
        prediction_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        name = (prediction_result.get("predicted_name") or "").strip().lower()

        if prediction_result.get("prediction_status") != "predicted" or not name:
            return {
                "confidence_score": None,
                "confidence_category": "unresolved",
                "supporting_evidence": [],
                "missing_or_contradictory_evidence": [
                    "No valid, non-obfuscated function name could be resolved from the available input."
                ],
                "uncertainty_notes": [
                    "Prediction status is unresolved; confidence score is not assigned."
                ],
                "score_breakdown": {},
            }

        code = (
            function_data.get("decompiled_code")
            or function_data.get("code")
            or ""
        )
        code_lower = code.lower()

        callees = [
            str(c) for c in (
                function_data.get("callees")
                or function_data.get("calls")
                or []
            )
        ]
        callers = [str(c) for c in (function_data.get("callers") or [])]
        strings = [str(s) for s in (function_data.get("strings") or [])]

        evidence: List[str] = []
        missing_or_contradictory: List[str] = []
        uncertainty: List[str] = []

        base_score = 20.0

        # 1. S_c: Code availability (0 to 20 pts)
        clean_code_len = len(code.strip())
        if clean_code_len >= 40:
            s_c = 20.0
            evidence.append(f"Sufficient decompiled code is available ({clean_code_len} characters).")
        elif clean_code_len >= 20:
            s_c = 10.0
            evidence.append(f"Brief decompiled code is available ({clean_code_len} characters).")
            missing_or_contradictory.append("Decompiled function body is brief, limiting structural context.")
        else:
            s_c = 0.0
            missing_or_contradictory.append("Decompiled code is missing or too short.")

        # 2. S_n: Name-token & semantic matches in code/strings (0 to 20 pts)
        name_tokens = self._tokens(name)
        meaningful_tokens = name_tokens - self.GENERIC_TOKENS
        if not meaningful_tokens:
            meaningful_tokens = name_tokens

        code_tokens = self._tokens(code)
        string_tokens = self._tokens(" ".join(strings))
        combined_code_tokens = code_tokens | string_tokens

        if "^=" in code_lower or "^" in code_lower:
            combined_code_tokens.add("xor")

        direct_matches = meaningful_tokens & combined_code_tokens
        semantic_matches = set()
        for tok in meaningful_tokens:
            expanded = self._expand_semantic_tokens({tok})
            if expanded & combined_code_tokens:
                semantic_matches.add(tok)

        if meaningful_tokens and semantic_matches:
            ratio = len(semantic_matches) / len(meaningful_tokens)
            s_n = round(20.0 * ratio, 1)
            if direct_matches:
                evidence.append(
                    "Function-name tokens occur directly in the code: "
                    + ", ".join(sorted(direct_matches))
                    + "."
                )
            semantic_only = semantic_matches - direct_matches
            if semantic_only:
                evidence.append(
                    "Predicted tokens align semantically with code operations: "
                    + ", ".join(sorted(semantic_only))
                    + "."
                )
        else:
            s_n = 0.0
            missing_or_contradictory.append(
                "No direct or semantic function-name token match was found in the code."
            )

        # 3. S_a: API / callee token matches (0 to 20 pts)
        callee_tokens = self._tokens(" ".join(callees))
        api_matches = set()
        for tok in meaningful_tokens:
            expanded = self._expand_semantic_tokens({tok})
            if expanded & callee_tokens:
                api_matches.add(tok)

        if api_matches:
            s_a = round(min(20.0, 10.0 + 10.0 * (len(api_matches) / max(len(meaningful_tokens), 1))), 1)
            evidence.append(
                f"Function-name concepts match available callees ({', '.join(callees[:5])}): "
                f"{', '.join(sorted(api_matches))}."
            )
        elif callees:
            s_a = 8.0
            evidence.append(
                f"Callee/API information is available ({', '.join(callees[:5])}), though direct name overlap was not found."
            )
        else:
            s_a = 0.0
            missing_or_contradictory.append("No callee/API information is available.")

        # 4. S_r: Caller context (up to 10 pts) + Candidate ranking separation (up to 10 pts) = 0 to 20 pts
        meaningful_callers = [
            c for c in callers if not re.fullmatch(r"(?:FUN|sub|func)_[0-9a-fA-F]+", c)
        ]
        if meaningful_callers:
            caller_pts = 10.0
            evidence.append(f"Caller context is available ({', '.join(meaningful_callers[:3])}).")
        elif callers:
            caller_pts = 5.0
            evidence.append(f"Caller reference is available ({', '.join(callers[:3])}), though stripped.")
        else:
            caller_pts = 0.0
            missing_or_contradictory.append("Caller context is unavailable.")

        candidates = prediction_result.get("candidates") or []
        if len(candidates) >= 2:
            margin = float(candidates[0][1]) - float(candidates[1][1])
            if margin >= 0.15:
                rank_pts = 10.0
                evidence.append(
                    f"The model clearly ranks '{candidates[0][0]}' above runner-up '{candidates[1][0]}' "
                    f"(score margin: +{margin:.3f})."
                )
            elif margin > 0.0:
                rank_pts = 5.0
                evidence.append(
                    f"The model ranks '{candidates[0][0]}' above runner-up '{candidates[1][0]}' "
                    f"(score margin: +{margin:.3f})."
                )
            else:
                rank_pts = 0.0
                uncertainty.append(
                    f"The top candidate is tied with '{candidates[1][0]}'."
                )
        else:
            rank_pts = 5.0
            uncertainty.append("Only one valid candidate passed validation; no runner-up comparison available.")

        s_r = round(caller_pts + rank_pts, 1)

        contradictions = self._check_contradictions(
            meaningful_tokens,
            code_lower,
            combined_code_tokens | callee_tokens
        )
        if contradictions:
            missing_or_contradictory.extend(contradictions)

        # Formula (3.1): C = min(100, 20 + S_c + S_n + S_a + S_r)
        final_score = round(min(100.0, base_score + s_c + s_n + s_a + s_r), 1)

        if final_score >= 70.0:
            category = "high"
        elif final_score >= 45.0:
            category = "moderate"
        else:
            category = "low"

        # Safety guard: Never assign 'high' confidence when code contradictions are detected
        if contradictions and category == "high":
            category = "moderate"
            uncertainty.append(
                "Confidence category was capped at 'moderate' because contradictory code evidence was detected."
            )

        uncertainty.append(
            "This is a heuristic score computed via C = min(100, 20 + S_c + S_n + S_a + S_r), "
            "not a calibrated probability of correctness."
        )
        uncertainty.append(
            "The predicted function name is an AI-generated interpretation based on available evidence "
            "and may differ from the original developer-assigned name."
        )

        return {
            "confidence_score": final_score,
            "confidence_category": category,
            "supporting_evidence": evidence,
            "missing_or_contradictory_evidence": missing_or_contradictory,
            "uncertainty_notes": uncertainty,
            "score_breakdown": {
                "base": base_score,
                "S_c_code_availability": s_c,
                "S_n_name_token_match": s_n,
                "S_a_api_token_match": s_a,
                "S_r_caller_and_ranking": s_r,
            },
        }