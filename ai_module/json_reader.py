import os
import re
import json
from typing import List, Dict, Any

# Absolute path to project root (SEMANTIXAI/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON_PATH = os.path.join(BASE_DIR, "sample_data", "functions.json")


def clean_symbol_name(symbol: str) -> str:
    """Normalize Ghidra thunk/import prefixes (e.g., EXTERNAL::strcmp -> strcmp)."""
    s = str(symbol).strip()
    s = re.sub(r"^(?:EXTERNAL::|__imp_|imp_|thunk_)", "", s)
    return s


def normalize_function_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Standardize field names from Ghidra/PyGhidra or sample JSON inputs."""
    func_id = (
        raw.get("id")
        or raw.get("address")
        or raw.get("function_address")
        or raw.get("obfuscated_name")
        or raw.get("name")
        or "unknown"
    )

    obfuscated_name = (
        raw.get("obfuscated_name")
        or raw.get("name")
        or str(func_id)
    )

    decompiled_code = (
        raw.get("decompiled_code")
        or raw.get("code")
        or ""
    )

    callers = raw.get("callers") or []
    if not isinstance(callers, list):
        callers = [str(callers)]

    callees = raw.get("callees") or raw.get("calls") or []
    if not isinstance(callees, list):
        callees = [str(callees)]

    strings = raw.get("strings") or []
    if not isinstance(strings, list):
        strings = [str(strings)]

    normalized = dict(raw)
    normalized.update({
        "id": str(func_id),
        "address": str(raw.get("address") or raw.get("function_address") or func_id),
        "obfuscated_name": str(obfuscated_name),
        "decompiled_code": str(decompiled_code),
        "callers": [clean_symbol_name(c) for c in callers if c],
        "callees": [clean_symbol_name(c) for c in callees if c],
        "strings": [str(s) for s in strings if s],
    })
    return normalized


def load_and_normalize_functions(file_path: str = None) -> List[Dict[str, Any]]:
    if file_path is None:
        file_path = DEFAULT_JSON_PATH

    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_list = []
    if isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict) and "functions" in data:
        raw_list = data["functions"]

    return [normalize_function_record(item) for item in raw_list if isinstance(item, dict)]