import sys
import os

# Dynamically force project root into Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from ai_module.prompt_generator import generate_semantic_prompt
from ai_module.name_predictor import is_valid_function_name, FunctionNamePredictor
from ai_module.confidence_engine import ConfidenceEngine
from ai_module.xai_engine import XAIEngine
from ai_module.main import process_single_function

class TestAIModules(unittest.TestCase):

    def test_01_prompt_generator(self):
        func_data = {
            "name": "FUN_00401000",
            "callers": ["main"],
            "calls": ["strcmp"],
            "code": "int FUN_00401000(char *s) {\r\n return strcmp(s, \"key\");\r\n}"
        }
        prompt = generate_semantic_prompt(func_data)
        self.assertIn("[TASK]: Predict Function Name", prompt)
        self.assertIn("[CALLERS]: main", prompt)
        self.assertIn("[CALLEES/APIS]: strcmp", prompt)
        self.assertNotIn("\r\n", prompt)

    def test_02_obfuscated_name_rejection(self):
        self.assertFalse(is_valid_function_name("sub_401000"))
        self.assertFalse(is_valid_function_name("FUN_00401000"))
        self.assertFalse(is_valid_function_name("process_data"))
        self.assertTrue(is_valid_function_name("compare_string_values"))
        self.assertTrue(is_valid_function_name("verify_password"))

    def test_03_confidence_engine_unresolved(self):
        engine = ConfidenceEngine()
        pred_res = {"predicted_name": None, "prediction_status": "unresolved"}
        conf = engine.calculate_confidence({}, pred_res)
        self.assertIsNone(conf["confidence_score"])
        self.assertEqual(conf["confidence_category"], "unresolved")

    def test_04_full_pipeline_integration(self):
        sample_func = {
            "address": "0x401000",
            "name": "FUN_00401000",
            "callers": ["main"],
            "calls": ["strcmp"],
            "code": "int FUN_00401000(char *a1) { return strcmp(a1, \"test\"); }"
        }
        predictor = FunctionNamePredictor()
        conf_engine = ConfidenceEngine()
        xai = XAIEngine()

        result = process_single_function(sample_func, predictor, conf_engine, xai)
        self.assertIn("function_address", result)
        self.assertIn("confidence_category", result)
        self.assertIn("explanation", result)

if __name__ == "__main__":
    unittest.main()