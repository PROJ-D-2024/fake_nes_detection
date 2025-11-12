from typing import Dict, Optional
import time
from transformers import pipeline

CANDIDATE_LABELS = ["REAL", "FAKE"]

class BaselineExpert:

    def __init__(self,
                 model_name: str = "roberta-large-mnli",
                 hypothesis_template: str = "This news is {}.",
                 device: Optional[int] = None):

        t0 = time.time()
        self.pipe = pipeline(
            task="zero-shot-classification",
            model=model_name,
            hypothesis_template=hypothesis_template,
            device=device if device is not None else -1
        )
        self.version = model_name
        self.init_ms = (time.time() - t0) * 1000.0

    def analyze(self, text: str) -> Dict:
        t0 = time.time()
        out = self.pipe(text, candidate_labels=CANDIDATE_LABELS, multi_label=False)

        scores = {lab: float(score) for lab, score in zip(out["labels"], out["scores"])}
        # Ensure both labels are present
        for lab in CANDIDATE_LABELS:
            scores.setdefault(lab, 0.0)

        label = max(scores.items(), key=lambda kv: kv[1])[0]
        confidence = float(scores[label])

        result = {
            "expert_name": "baseline",
            "version": self.version,
            "inference_ms": (time.time() - t0) * 1000.0,
            "label": label,              # "REAL" or "FAKE"
            "confidence": confidence,    # 0..1
            "scores": scores,            # full per-class scores
            "spans": [],
            "evidence": [],
            "raw": {
                "sequence": out.get("sequence", None),
                "hypothesis_template": getattr(self.pipe, "hypothesis_template", None)
            }
        }
        return result
