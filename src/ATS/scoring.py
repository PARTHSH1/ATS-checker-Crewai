"""Deterministic scoring: keyword coverage, TF-IDF cosine and embedding similarity.

These numbers are computed in Python, not guessed by the LLM, so the same
resume + JD always gives the same score.
"""
import json
import re
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 120  # MiniLM truncates at 256 word-pieces; keep chunks well under that

# Final score weights. Content is a blend of computed similarity and the LLM's view.
W_CONTENT, W_FORMAT, W_SECTIONS = 0.5, 0.2, 0.3
W_COMPUTED_IN_CONTENT = 0.6
W_KEYWORD, W_SEMANTIC, W_TFIDF = 0.4, 0.4, 0.2


def normalize_keyword(kw: str) -> str:
    kw = kw.strip().strip("'\"`").lower()
    # keep + and # (C++, C#), drop other punctuation so "Node.js" == "nodejs"
    return re.sub(r"[^a-z0-9+#]", "", kw)


def parse_keyword_list(raw: str) -> List[str]:
    """Parse an LLM reply into a clean, de-duplicated keyword list.

    Accepts JSON ({"keywords": [...]} or [...]) or a bracketed comma list.
    """
    data = extract_json(raw)
    if isinstance(data, dict):
        data = data.get("keywords", [])
    if not isinstance(data, list):
        match = re.search(r"\[(.*?)\]", raw, re.S)
        data = (match.group(1) if match else raw).split(",")

    seen, out = set(), []
    for item in data:
        text = str(item).strip().strip("'\"`")
        key = normalize_keyword(text)
        if key and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def extract_json(raw: str):
    """Return the first JSON object/array found in an LLM reply, or None."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    for candidate in (raw, *re.findall(r"(\{.*\}|\[.*\])", raw, re.S)):
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def keyword_coverage(resume_kw: List[str], job_kw: List[str]) -> Tuple[float, List[str], List[str]]:
    """Share of JD keywords present in the resume (0-1), plus matched / missing lists."""
    resume_norm = {normalize_keyword(k) for k in resume_kw}
    matched = [k for k in job_kw if normalize_keyword(k) in resume_norm]
    missing = [k for k in job_kw if normalize_keyword(k) not in resume_norm]
    score = len(matched) / len(job_kw) if job_kw else 0.0
    return score, matched, missing


def tfidf_cosine(resume_text: str, job_text: str) -> float:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vec.fit_transform([resume_text, job_text])
    return float(cosine_similarity(matrix[0], matrix[1])[0, 0])


def _chunks(text: str, size: int = CHUNK_WORDS) -> List[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def semantic_similarity(resume_text: str, job_text: str) -> float:
    """How well the resume covers each part of the JD (0-1).

    For every JD chunk take its best-matching resume chunk, then average.
    Chunking avoids the model silently truncating long documents.
    """
    model = _embedder()
    r = model.encode(_chunks(resume_text), normalize_embeddings=True)
    j = model.encode(_chunks(job_text), normalize_embeddings=True)
    sims = j @ r.T
    return float(np.clip(sims.max(axis=1).mean(), 0.0, 1.0))


def computed_content_score(keyword: float, semantic: float, tfidf: float) -> float:
    """0-100 score from the deterministic signals only."""
    return 100 * (W_KEYWORD * keyword + W_SEMANTIC * semantic + W_TFIDF * tfidf)


def final_score(computed: float, llm_content: float, llm_format: float, llm_sections: float) -> float:
    content = W_COMPUTED_IN_CONTENT * computed + (1 - W_COMPUTED_IN_CONTENT) * llm_content
    return round(W_CONTENT * content + W_FORMAT * llm_format + W_SECTIONS * llm_sections, 1)


def clamp_score(value) -> float:
    try:
        return float(min(100, max(0, float(value))))
    except (TypeError, ValueError):
        return 0.0
