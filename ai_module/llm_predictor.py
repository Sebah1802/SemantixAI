import os
import torch
from typing import List, Tuple, Optional
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEFAULT_MODEL_PATH = "./models/semantix_codet5"

class CodeT5Predictor:
    _instance: Optional['CodeT5Predictor'] = None

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self._load_model()

    @classmethod
    def get_instance(cls, model_path: str = DEFAULT_MODEL_PATH) -> 'CodeT5Predictor':
        if cls._instance is None:
            cls._instance = CodeT5Predictor(model_path)
        return cls._instance

    def _load_model(self):
        if not os.path.exists(self.model_path):
            # Fallback to base pretrained model if local checkpoint directory does not exist
            load_target = "Salesforce/codet5-base"
        else:
            load_target = self.model_path

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(load_target)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(load_target)
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load CodeT5 model checkpoint from {load_target}: {str(e)}")

    def predict_candidates(self, prompt: str, num_candidates: int = 3, max_length: int = 64) -> List[Tuple[str, float]]:
        if not prompt or not self.model or not self.tokenizer:
            return []

        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=max(num_candidates, 4),
                num_return_sequences=num_candidates,
                return_dict_in_generate=True,
                output_scores=True
            )

        candidates = []
        # Calculate sequence log likelihood / normalized scores
        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )

        for i, seq in enumerate(outputs.sequences):
            pred_text = self.tokenizer.decode(
                seq,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            ).strip()            
            # Calculate mean token log likelihood score
            seq_score = transition_scores[i].sum().item() / max(len(transition_scores[i]), 1)
            candidates.append((pred_text, seq_score))

        return candidates