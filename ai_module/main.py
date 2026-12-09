import os
import json
import argparse
from typing import Dict, Any, List

from ai_module.json_reader import load_and_normalize_functions, BASE_DIR
from ai_module.name_predictor import FunctionNamePredictor
from ai_module.confidence_engine import ConfidenceEngine
from ai_module.xai_engine import XAIEngine

DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "outputs", "predictions.json")


def process_single_function(
    function_data: Dict[str, Any],
    predictor: FunctionNamePredictor,
    confidence_engine: ConfidenceEngine,
    xai_engine: XAIEngine
) -> Dict[str, Any]:
    # Module 2: AI Function Name Recovery
    prediction = predictor.predict_function_name(function_data)

    # Module 3: Heuristic Confidence Scoring
    confidence = confidence_engine.calculate_confidence(
        function_data,
        prediction
    )

    # Module 4: Explainable AI (Supporting + Contrastive + Uncertainty)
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
        "prediction_status": prediction.get("prediction_status"),
        "confidence_score": confidence.get("confidence_score"),
        "confidence_category": confidence.get("confidence_category"),
        "supporting_evidence": confidence.get("supporting_evidence", []),
        "observed_operations": explanation.get("observed_operations", []),
        "relevant_apis": explanation.get("relevant_apis", []),
        "relevant_strings": explanation.get("relevant_strings", []),
        "contextual_clues": explanation.get("contextual_clues", []),
        "alternative_predictions": explanation.get("alternative_predictions", []),
        "contrastive_explanations": explanation.get("contrastive_explanations", []),
        "missing_or_contradictory_evidence": explanation.get("missing_or_contradictory_evidence", []),
        "uncertainty_notes": confidence.get("uncertainty_notes", []),
        "explanation": explanation.get("explanation"),
        "score_breakdown": confidence.get("score_breakdown", {}),
        "model_source": prediction.get("model_source", ""),
    }


def process_all_functions(
    functions: List[Dict[str, Any]],
    output_path: str = DEFAULT_OUTPUT_PATH
) -> List[Dict[str, Any]]:
    predictor = FunctionNamePredictor()
    confidence_engine = ConfidenceEngine()
    xai_engine = XAIEngine()

    print(f"[INFO] Loaded model: {predictor.llm.model_source} on device: {predictor.llm.device}")

    results: List[Dict[str, Any]] = []

    for index, function_data in enumerate(functions, start=1):
        func_id = function_data.get("id", "unknown")
        print(f"[INFO] Processing function {index}/{len(functions)}: {func_id}")

        try:
            result = process_single_function(
                function_data,
                predictor,
                confidence_engine,
                xai_engine
            )
            results.append(result)

        except Exception as error:
            print(f"[ERROR] Failed to process function {func_id}: {error}")
            results.append({
                "function_address": function_data.get("address") or func_id,
                "original_name": function_data.get("obfuscated_name") or func_id,
                "predicted_name": None,
                "prediction_status": "error",
                "confidence_score": None,
                "confidence_category": "unresolved",
                "supporting_evidence": [],
                "observed_operations": [],
                "relevant_apis": function_data.get("callees") or [],
                "relevant_strings": function_data.get("strings") or [],
                "contextual_clues": [],
                "alternative_predictions": [],
                "contrastive_explanations": [],
                "missing_or_contradictory_evidence": [f"Processing error: {error}"],
                "uncertainty_notes": [str(error)],
                "explanation": "The function could not be processed due to an internal error.",
                "score_breakdown": {},
                "model_source": predictor.llm.model_source,
            })

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[SUCCESS] Saved {len(results)} structured predictions to: {output_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SEMANTIX AI - Modules 2, 3, and 4 Pipeline")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input functions.json (defaults to sample_data/functions.json)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to output predictions.json (defaults to outputs/predictions.json)"
    )
    args = parser.parse_args()

    functions = load_and_normalize_functions(args.input)

    if not functions:
        print("[WARNING] No functions were loaded.")
    else:
        results = process_all_functions(functions, output_path=args.output)
        print("\n========== SEMANTIX AI RESULTS ==========")
        print(json.dumps(results, indent=2))