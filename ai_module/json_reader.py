import os
import json
from typing import List, Dict, Any

# Get absolute path to project root (SemantixAI/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON_PATH = os.path.join(BASE_DIR, "sample_data", "functions.json")

def load_and_normalize_functions(file_path: str = None) -> List[Dict[str, Any]]:
    if file_path is None:
        file_path = DEFAULT_JSON_PATH

    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Return list of normalized functions
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "functions" in data:
        return data["functions"]
    return []