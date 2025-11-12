
from typing import Dict, List, Optional
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .common import naive_sentence_split
from .logic_rules import compile_anchors


DEFAULT_LABELS = [
    "ad_hominem",
    "appeal_to_authority",
    "appeal_to_majority",
    "false_cause_post_hoc",
    "hasty_generalization",
    "slippery_slope",
    "strawman",
    "red_herring",
    "circular_reasoning"
]

GENERIC_LABELS = {"fallacy of relevance", "fallacy of logic"}

class LogicExpert:


    def __init__(self,
                 use_model: bool = False,
                 model_id: Optional[str] = None,
                 labels: Optional[List[str]] = None,
                 device: Optional[str] = None,
                 prob_threshold: float = 0.7):
        self.version = "logic-v2"
        self.use_model = use_model
        self.labels = labels or DEFAULT_LABELS
        self.prob_threshold = prob_threshold
        self.anchors = compile_anchors()

        self.device = device or ("cuda" if (torch.cuda.is_available() and use_model) else "cpu")

        if self.use_model:
            if not model_id:
                model_id = "q3fer/distilbert-base-fallacy-classification"
            t0 = time.time()
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
            self.model.eval().to(self.device)

            id2label = getattr(self.model.config, "id2label", None)
            if id2label and isinstance(id2label, dict) and len(id2label) == self.model.config.num_labels:
                self.labels = [id2label[i] for i in range(len(id2label))]

            self.version = f"logic-v2:{model_id} ({self.device})"
            self.init_ms = (time.time() - t0) * 1000.0
        else:
            self.model = None
            self.tokenizer = None
            self.init_ms = 0.0

    def _predict_sentence(self, sent: str) -> List[float]:
        if not self.use_model:
            return [0.0] * len(self.labels)
        toks = self.tokenizer(sent, truncation=True, padding=False, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**toks).logits.squeeze(0)  # [num_labels]
            probs = torch.sigmoid(logits).detach().cpu().tolist()
        return probs

    def analyze(self, text: str) -> Dict:
        t0 = time.time()
        sents = naive_sentence_split(text)
        findings: List[Dict] = []
        anchors_all: List[Dict] = []
        scores_agg = {lbl: 0.0 for lbl in self.labels}
        flagged_any = False
        max_conf = 0.0

        strong_tau = max(self.prob_threshold + 0.15, 0.75)

        for (s_start, s_end, s_txt) in sents:
            probs = self._predict_sentence(s_txt)

            for lbl, p in zip(self.labels, probs):
                scores_agg[lbl] = max(scores_agg[lbl], float(p))

            inner = []
            for typ, patterns in self.anchors.items():
                for rgx in patterns:
                    for m in rgx.finditer(text, pos=s_start, endpos=s_end):
                        inner.append({
                            "type": typ,
                            "start": m.start(),
                            "end": m.end(),
                            "text": text[m.start():m.end()],
                            "score": 0.6  # fixed; tune later
                        })
            anchors_all.extend(inner)
            has_anchor = bool(inner)

            sentence_flags = [(lbl, float(p)) for lbl, p in zip(self.labels, probs) if p >= self.prob_threshold]

            if len(sentence_flags) == 1 and sentence_flags[0][0] in GENERIC_LABELS:
                sentence_flags = []

            for lbl, p in sentence_flags:
                if p >= strong_tau or (p >= self.prob_threshold and has_anchor):
                    flagged_any = True
                    max_conf = max(max_conf, p)
                    findings.append({
                        "type": lbl,
                        "start": s_start,
                        "end": s_end,
                        "text": s_txt,
                        "score": p
                    })

        label = "FLAGGED" if flagged_any else "OK"
        confidence = max_conf if flagged_any else 1.0 - max(scores_agg.values()) if scores_agg else 1.0

        return {
            "expert_name": "logic",
            "version": self.version,
            "inference_ms": (time.time() - t0) * 1000.0,
            "label": label,
            "confidence": float(confidence),
            "scores": scores_agg,
            "spans": findings + anchors_all,
            "evidence": [],
            "raw": {
                "num_sentences": len(sents),
                "prob_threshold": self.prob_threshold,
                "strong_tau": strong_tau,
                "device": self.device,
                "use_model": self.use_model
            }
        }
