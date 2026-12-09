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
    code_str = re.sub(r"\s+", " ", code_str).strip()

    # Replace stripped Ghidra/IDA placeholder names (FUN_xxxx, sub_xxxx) with neutral 'func'
    code_str = re.sub(r"\b(?:FUN|sub|func)_[0-9a-fA-F]+\b", "func", code_str)
    return code_str


def generate_semantic_prompt(function_data: Dict[str, Any]) -> str:
    """Create a semantic prompt matching the fine-tuned CodeT5 input format."""
    func_name = (
        function_data.get("obfuscated_name")
        or function_data.get("name")
        or ""
    )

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
        if str(c) not in IGNORE_SYMBOLS and not re.fullmatch(r"(?:FUN|sub|func)_[0-9a-fA-F]+", str(c))
    ]

    callees = (
        function_data.get("callees")
        or function_data.get("calls")
        or []
    )
    callees = [
        str(c) for c in callees
        if str(c) not in IGNORE_SYMBOLS
    ]

    strings = function_data.get("strings") or []

    callers_text = ", ".join(callers) if callers else "none"
    callees_text = ", ".join(callees) if callees else "none"

    if not code and not callees:
        return ""

    prompt = (
        f"Decompiled function: {code} "
        f"Called functions: {callees_text} "
        f"Callers: {callers_text}"
    )

    if strings:
        cleaned_strings = ", ".join(repr(str(s)) for s in strings[:5])
        prompt += f" Strings: {cleaned_strings}"

    return prompt