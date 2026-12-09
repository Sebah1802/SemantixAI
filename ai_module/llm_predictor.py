import os
import torch
from typing import List, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "semantix_codet5")


class CodeT5Predictor:
    _instance: Optional["CodeT5Predictor"] = None

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.model_source = ""
        self.tokenizer = None
        self.model = None
        self._load_model()

    @classmethod
    def get_instance(cls, model_path: str = DEFAULT_MODEL_PATH) -> "CodeT5Predictor":
        if cls._instance is None:
            cls._instance = CodeT5Predictor(model_path)
        return cls._instance

    def _load_model(self):
        if os.path.exists(self.model_path) and os.path.isdir(self.model_path):
            load_target = self.model_path
            self.model_source = f"fine-tuned ({os.path.basename(self.model_path)})"
        else:
            load_target = "Salesforce/codet5-base"
            self.model_source = "pretrained (Salesforce/codet5-base)"

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(load_target)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(load_target)
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load CodeT5 model checkpoint from {load_target}: {str(e)}")

    def predict_candidates(
        self,
        prompt: str,
        num_candidates: int = 5,
        max_length: int = 32
    ) -> List[Tuple[str, float]]:
        if not prompt or not self.model or not self.tokenizer:
            return []

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=256,
            truncation=True
        ).to(self.device)

        num_beams = max(num_candidates, 5)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                num_return_sequences=num_candidates,
                early_stopping=True,
                return_dict_in_generate=True,
                output_scores=True
            )

        transition_scores = self.model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            normalize_logits=True
        )

        candidates: List[Tuple[str, float]] = []
        for i, seq in enumerate(outputs.sequences):
            pred_text = self.tokenizer.decode(
                seq,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            ).strip()
            seq_score = transition_scores[i].sum().item() / max(len(transition_scores[i]), 1)
            candidates.append((pred_text, float(seq_score)))

        return candidates