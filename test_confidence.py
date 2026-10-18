from ai_module.confidence_engine import ConfidenceEngine

engine = ConfidenceEngine()

function_data = {
    "decompiled_code": """
        int check_credentials(char *user, char *pass) {
            return strcmp(user, "admin") == 0 &&
                   strcmp(pass, "secret") == 0;
        }
    """,
    "callees": ["strcmp"],
    "callers": ["main"]
}

prediction_result = {
    "predicted_name": "check_credentials",
    "prediction_status": "predicted",
    "candidates": [
        ("check_credentials", -0.2),
        ("verify_credentials", -0.5)
    ]
}

result = engine.calculate_confidence(
    function_data,
    prediction_result
)

print("\n========== CONFIDENCE TEST ==========")
print("Score:", result["confidence_score"])
print("Category:", result["confidence_category"])

print("\nSupporting evidence:")
for item in result["supporting_evidence"]:
    print("-", item)

print("\nUncertainty notes:")
for item in result["uncertainty_notes"]:
    print("-", item)