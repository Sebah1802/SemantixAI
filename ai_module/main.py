from typing import Dict, Any

from ai_module.json_reader import load_and_normalize_functions
from ai_module.name_predictor import FunctionNamePredictor
from ai_module.confidence_engine import ConfidenceEngine
from ai_module.xai_engine import XAIEngine


def process_single_function(
    function_data: Dict[str, Any],
    predictor: FunctionNamePredictor,
    confidence_engine: ConfidenceEngine,
    xai_engine: XAIEngine
) -> Dict[str, Any]:

    # Module 1: AI Function Name Recovery
    prediction = predictor.predict_function_name(function_data)

    # Module 2: Confidence Scoring
    confidence = confidence_engine.calculate_confidence(
        function_data,
        prediction
    )

    # Module 3: Explainable AI
    explanation = xai_engine.generate_explanation(
        function_data,
        prediction,
        confidence
    )

    return {
        "function_address": (
            function_data.get("address")
            or function_data.get("function_address")
            or function_data.get("id")
            or "unknown"
        ),
        "original_name": (
            function_data.get("obfuscated_name")
            or function_data.get("name")
            or function_data.get("id")
            or "unknown"
        ),
        "predicted_name": prediction.get("predicted_name"),
        "confidence_score": confidence.get("confidence_score"),
        "confidence_category": confidence.get("confidence_category"),
        "prediction_status": prediction.get("prediction_status"),
        "supporting_evidence": confidence.get("supporting_evidence", []),
        "explanation": explanation.get("explanation"),
        "observed_operations": explanation.get("observed_operations", []),
        "contextual_clues": explanation.get("contextual_clues", []),
        "uncertainty_notes": confidence.get("uncertainty_notes", [])
    }


def process_all_functions(functions):

    predictor = FunctionNamePredictor()
    confidence_engine = ConfidenceEngine()
    xai_engine = XAIEngine()

    results = []

    for index, function_data in enumerate(functions, start=1):
        print(
            f"\n[INFO] Processing function "
            f"{index}/{len(functions)}: "
            f"{function_data.get('id', 'unknown')}"
        )

        try:
            result = process_single_function(
                function_data,
                predictor,
                confidence_engine,
                xai_engine
            )

            results.append(result)
            print(result)

        except Exception as error:
            print(
                f"[ERROR] Failed to process function "
                f"{function_data.get('id', 'unknown')}: {error}"
            )

            results.append({
                "function_address": (
                    function_data.get("address")
                    or function_data.get("id")
                    or "unknown"
                ),
                "original_name": (
                    function_data.get("obfuscated_name")
                    or function_data.get("name")
                    or "unknown"
                ),
                "predicted_name": None,
                "confidence_score": None,
                "confidence_category": "unresolved",
                "prediction_status": "error",
                "supporting_evidence": [],
                "explanation": "The function could not be processed.",
                "observed_operations": [],
                "contextual_clues": [],
                "uncertainty_notes": [str(error)]
            })

    return results


if __name__ == "__main__":

    functions = load_and_normalize_functions()

    if not functions:
        print("[WARNING] No functions were loaded.")
    else:
        results = process_all_functions(functions)

        print("\n========== SEMANTIX AI RESULTS ==========")

        for result in results:
            print(result)