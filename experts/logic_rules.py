import re
from typing import Dict, List

ANCHORS = {
    "hasty_generalization": [
        r"\bevery(one|body|thing)\b", r"\balways\b", r"\bnever\b", r"\ball\b",
        r"\bno\s+one\b", r"\b(nobody|nothing)\b"
    ],
    "appeal_to_authority": [
        r"\bas (experts|scientists|doctors) (say|agree|confirm)\b",
        r"\bauthorities\b", r"\baccording to (?:the )?(experts|scientists)\b"
    ],
    "appeal_to_majority": [
        r"\bmost (people|of us|voters)\b", r"\beverybody knows\b", r"\bcommon sense\b"
    ],
    "false_cause_post_hoc": [
        r"\bafter\b.*\btherefore\b", r"\bbecause\b.*\bthen\b", r"\bpost hoc\b"
    ],
    "contrast_shift": [
        r"\bhowever\b", r"\bbut\b", r"\byet\b", r"\bnevertheless\b"
    ]
}

def compile_anchors() -> Dict[str, List[re.Pattern]]:
    return {
        t: [re.compile(p, flags=re.IGNORECASE) for p in pats]
        for t, pats in ANCHORS.items()
    }
