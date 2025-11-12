from __future__ import annotations
from typing import Dict, List, Tuple
import re, time
from math import exp

INTENSIFIERS = [
    r"\bobviously\b", r"\bclearly\b", r"\bundeniably\b", r"\babsolutely\b",
    r"\btotally\b", r"\bdefinitely\b", r"\bsurely\b"
]

HYPERBOLE = [
    r"\balways\b", r"\bnever\b", r"\bevery(body|one|thing)\b",
    r"\bnothing\b", r"\bcompletely\b", r"\bdisaster\b", r"\bcatastrophe\b",
    r"\bthe (?:best|worst)\b"
]

SLURS_LIGHT = [  # keep it mild/academic; extend privately if needed
    r"\bidiot\b", r"\bstupid\b", r"\bmoron\b", r"\bliar\b", r"\bfool\b",
]

WE_GROUP = r"\b(we|us|our|ours)\b"
THEY_GROUP = r"\b(they|them|their|theirs)\b"

ALL_CAPS = r"\b[A-Z]{3,}\b"
EXCLAM = r"!{2,}"   # two or more exclamation marks

# Rhetorical questions: question ending + cue phrases
RHET_Q = [
    r"\?\s*$",
    r"\b(don't you|isn't it|aren't you|who would|how could|why would)\b.*\?$"
]

# === Weights per device (tunable) ===
W = {
    "all_caps": 0.6,
    "exclamation": 0.6,
    "we_they": 0.7,
    "intensifier": 0.5,
    "hyperbole": 0.5,
    "slur": 0.8,
    "rhetorical_q": 0.6,
    "repetition": 0.5
}

DEFAULT_ALPHA = 4.0     # saturation parameter for strength
DEFAULT_THRESHOLD = 0.5 # label decision threshold

# === Sentence splitter with offsets (same style as logic) ===
SENT_SPLIT = re.compile(r"([.?!])([\s\"')\]]+|$)")

def split_sentences(text: str) -> List[Tuple[int, int, str]]:
    sents, start = [], 0
    for m in SENT_SPLIT.finditer(text):
        end = m.end()
        chunk = text[start:end].strip()
        if chunk:
            # trim left spaces but preserve global offsets
            real_start = start
            while real_start < end and text[real_start].isspace():
                real_start += 1
            sents.append((real_start, end, text[real_start:end]))
        start = end
    if start < len(text):
        tail = text[start:].strip()
        if tail:
            real_start = start
            while real_start < len(text) and text[real_start].isspace():
                real_start += 1
            sents.append((real_start, len(text), text[real_start:len(text)]))
    return sents

# === N-gram repetition (2-3 grams, >=3 occurrences) ===
TOKEN = re.compile(r"[A-Za-z']+")
def find_repetition_spans(text: str, n_min=2, n_max=3, min_count=3) -> List[Dict]:
    tokens = [(m.group(0).lower(), m.start(), m.end()) for m in TOKEN.finditer(text)]
    spans: List[Dict] = []
    for n in range(n_min, n_max+1):
        index = {}
        for i in range(len(tokens)-n+1):
            key = tuple(tok for tok,_,__ in tokens[i:i+n])
            index.setdefault(key, []).append(i)
        for key, idxs in index.items():
            if len(idxs) >= min_count:
                # add each occurrence as span
                for i in idxs:
                    s = tokens[i][1]
                    e = tokens[i+n-1][2]
                    spans.append({"type":"repetition","start":s,"end":e,"text":text[s:e],"score":W["repetition"]})
    return spans

def _compile_list(patterns: List[str]) -> List[re.Pattern]:
    return [re.compile(p, flags=re.IGNORECASE) for p in patterns]

# pre-compiled
RX_INT = _compile_list(INTENSIFIERS)
RX_HYP = _compile_list(HYPERBOLE)
RX_SLUR = _compile_list(SLURS_LIGHT)
RX_RQ  = _compile_list(RHET_Q)
RX_ALL_CAPS = re.compile(ALL_CAPS)
RX_EXCLAM   = re.compile(EXCLAM)
RX_WE = re.compile(WE_GROUP, flags=re.IGNORECASE)
RX_THEY = re.compile(THEY_GROUP, flags=re.IGNORECASE)

class RhetoricExpert:

    def __init__(self, alpha: float = DEFAULT_ALPHA, threshold: float = DEFAULT_THRESHOLD):
        self.version = "rhetoric-rules-0.1"
        self.alpha = alpha
        self.threshold = threshold

    def _add_regex_spans(self, rx: re.Pattern, typ: str, text: str, start: int = 0, end: int | None = None, score: float = 0.5) -> List[Dict]:
        end = end if end is not None else len(text)
        return [{"type":typ,"start":m.start(),"end":m.end(),"text":text[m.start():m.end()],"score":score}
                for m in rx.finditer(text, start, end)]

    def _add_list_spans(self, rxs: List[re.Pattern], typ: str, text: str, start: int = 0, end: int | None = None, score: float = 0.5) -> List[Dict]:
        spans = []
        for rx in rxs:
            spans.extend(self._add_regex_spans(rx, typ, text, start, end, score))
        return spans

    def analyze(self, text: str) -> Dict:
        t0 = time.time()
        spans: List[Dict] = []

        # 1) Sentence-level passes (we-vs-they, rhetorical questions, exclamations)
        for s_start, s_end, s_txt in split_sentences(text):
            we = list(RX_WE.finditer(text, s_start, s_end))
            they = list(RX_THEY.finditer(text, s_start, s_end))
            if we and they:
                # mark both groups explicitly
                for m in we:
                    spans.append({"type":"we_they","start":m.start(),"end":m.end(),"text":text[m.start():m.end()],"score":W["we_they"]})
                for m in they:
                    spans.append({"type":"we_they","start":m.start(),"end":m.end(),"text":text[m.start():m.end()],"score":W["we_they"]})

            # rhetorical questions
            for rx in RX_RQ:
                for m in rx.finditer(s_txt):
                    s = s_start + m.start()
                    e = s_start + m.end()
                    spans.append({"type":"rhetorical_q","start":s,"end":e,"text":text[s:e],"score":W["rhetorical_q"]})

            # exclamations inside sentence
            spans.extend(self._add_regex_spans(RX_EXCLAM, "exclamation", text, s_start, s_end, W["exclamation"]))

        # 2) Document-level passes (ALL-CAPS, intensifiers, hyperbole, slurs)
        spans.extend(self._add_regex_spans(RX_ALL_CAPS, "all_caps", text, score=W["all_caps"]))
        spans.extend(self._add_list_spans(RX_INT, "intensifier", text, score=W["intensifier"]))
        spans.extend(self._add_list_spans(RX_HYP, "hyperbole", text, score=W["hyperbole"]))
        spans.extend(self._add_list_spans(RX_SLUR, "slur", text, score=W["slur"]))

        # 3) N-gram repetition (emphasis by repetition)
        spans.extend(find_repetition_spans(text, 2, 3, 3))

        # 4) Aggregate strength
        # Sum weights; merge overlapping identical spans is optional (keep simple)
        S = sum(s["score"] for s in spans)
        strength = 1.0 - exp(-S / max(1e-6, self.alpha))  # smooth saturation

        label = "MANIPULATIVE" if strength >= self.threshold else "NEUTRAL"
        result = {
            "expert_name": "rhetoric",
            "version": self.version,
            "inference_ms": (time.time() - t0) * 1000.0,
            "label": label,
            "confidence": float(strength),
            "scores": {"manipulative": float(strength), "neutral": float(1.0 - strength)},
            "spans": spans,
            "evidence": [],
            "raw": {
                "alpha": self.alpha,
                "threshold": self.threshold,
                "counts": {
                    "all_caps": sum(1 for s in spans if s["type"]=="all_caps"),
                    "exclamation": sum(1 for s in spans if s["type"]=="exclamation"),
                    "we_they": sum(1 for s in spans if s["type"]=="we_they"),
                    "intensifier": sum(1 for s in spans if s["type"]=="intensifier"),
                    "hyperbole": sum(1 for s in spans if s["type"]=="hyperbole"),
                    "slur": sum(1 for s in spans if s["type"]=="slur"),
                    "rhetorical_q": sum(1 for s in spans if s["type"]=="rhetorical_q"),
                    "repetition": sum(1 for s in spans if s["type"]=="repetition"),
                }
            }
        }
        return result
