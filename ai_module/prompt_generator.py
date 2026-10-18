import re
from typing import Dict, Any

IGNORE_SYMBOLS = {
    "_text", "_start", "__main", "__x86.get_pc_thunk.bx",
    "__libc_start_main", "_init", "_fini", "__stack_chk_fail"
}


def clean_decompiled_code(code_str: str) -> str:
    if not code_str:
        return ""

    code_str = code_str.replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", code_str).strip()


def generate_semantic_prompt(function_data: Dict[str, Any]) -> str:
    """Create an input in the same format used by the training dataset."""

    func_name = function_data.get("name", "")

    if func_name in IGNORE_SYMBOLS:
        return ""

    code = (
        function_data.get("decompiled_code")
        or function_data.get("code")
        or ""
    )

    code = clean_decompiled_code(code)

    callers = function_data.get("callers") or []
    callers = [
        str(c) for c in callers
        if str(c) not in IGNORE_SYMBOLS
    ]

    callees = (
        function_data.get("callees")
        or function_data.get("calls")
        or []
    )

    callers_text = ", ".join(callers) if callers else "none"
    callees_text = ", ".join(map(str, callees)) if callees else "none"

    if not code and not callees:
        return ""

    return (
        f"Decompiled function: {code} "
        f"Called functions: {callees_text} "
        f"Callers: {callers_text}"
    )