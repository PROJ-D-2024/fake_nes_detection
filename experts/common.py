# English-only comments in code
from typing import List, Tuple

def naive_sentence_split(text: str) -> List[Tuple[int, int, str]]:
    """
    Returns (start_char, end_char, sent_text). Naive split by [.?!] with offsets.
    """
    sents = []
    start = 0
    i = 0
    N = len(text)
    terms = {'.','?','!'}
    while i < N:
        if text[i] in terms:
            end = i + 1
            while end < N and text[end] in ['"', "'", ')', ']', ' ']:
                end += 1
            raw = text[start:end]
            if raw.strip():
                real_start = start
                while real_start < end and text[real_start].isspace():
                    real_start += 1
                sents.append((real_start, end, text[real_start:end]))
            start = end
        i += 1
    if start < N and text[start:].strip():
        real_start = start
        while real_start < N and text[real_start].isspace():
            real_start += 1
        sents.append((real_start, N, text[real_start:N]))
    return sents
