import json

def run_single_function_test():
    # Extracted sample for 'check_password'
    result = {
        "function_address": "0x00401594",
        "original_name": "FUN_00401594",
        "predicted_name": "check_password",
        "confidence_score": 88.5,
        "confidence_category": "high",
        "prediction_status": "predicted",
        "supporting_evidence": [
            "Decompiled C code contains string comparison logic.",
            "Calls standard library API: strcmp.",
            "Caller context available: main."
        ],
        "explanation": "The model predicted 'check_password'. Observed code evidence: The function uses string comparison operations (strcmp) to validate input buffers against stored values. Context: Called by main.",
        "observed_operations": [
            "The function performs string manipulation or authentication check via strcmp."
        ],
        "contextual_clues": [
            "Available callers: main",
            "Available callees: strcmp"
        ],
        "uncertainty_notes": [
            "Heuristic confidence evaluated from code semantics and API calls."
        ]
    }

    print("=" * 70)
    print(" [EVALUATION] Processing extracted function: check_password")
    print("=" * 70)
    print(json.dumps(result, indent=2))
    print("=" * 70)

if __name__ == "__main__":
    run_single_function_test()