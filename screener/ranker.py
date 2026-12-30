"""Score resumes against a job description and explain every score."""
import re
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .parsing import redact, split_chunks
from .skills import extract_skills

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_WEIGHTS = {"skills": 0.45, "semantic": 0.35, "keywords": 0.20}
YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", re.I)


@lru_cache(maxsize=1)
def load_model():
    """Return the embedding model, or None if it cannot be loaded."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(MODEL_NAME)
    except Exception as error:  # not installed, or no network for the download
        print(f"Semantic model unavailable: {error}")
        return None


def _semantic(jd: str, resumes: list[str], model):
    """For each JD line take its closest resume line, then average."""
    jd_chunks = split_chunks(jd) or [jd]
    jd_vecs = model.encode(jd_chunks, normalize_embeddings=True)
    results = []
    for resume in resumes:
        chunks = split_chunks(resume) or [resume]
        sims = jd_vecs @ model.encode(chunks, normalize_embeddings=True).T
        best = sims.argmax(axis=1)
        score = float(sims.max(axis=1).clip(0, 1).mean())
        top = sorted(range(len(jd_chunks)), key=lambda i: -sims[i, best[i]])[:3]
        evidence = [{"requirement": jd_chunks[i], "resume_line": chunks[best[i]],
                     "similarity": round(float(sims[i, best[i]]), 2)} for i in top]
        results.append((score, evidence))
    return results


def _keywords(jd: str, resumes: list[str]):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([jd] + resumes)
    terms = vectorizer.get_feature_names_out()
    scores = cosine_similarity(matrix[0], matrix[1:])[0]
    results = []
    for i, score in enumerate(scores):
        overlap = matrix[0].multiply(matrix[i + 1]).toarray()[0]
        top = [terms[j] for j in overlap.argsort()[::-1][:8] if overlap[j] > 0]
        results.append((float(score), top))
    return results


def rank(job_description: str, resumes: dict[str, str], weights: dict | None = None,
         required_skills: set[str] | None = None, use_semantic: bool = True) -> list[dict]:
    """resumes maps a candidate label (usually the file name) to resume text."""
    if not job_description.strip():
        raise ValueError("Job description is empty")
    if not resumes:
        raise ValueError("No resumes to rank")

    jd = redact(job_description)
    names = list(resumes)
    texts = [redact(resumes[n]) for n in names]
    required = extract_skills(jd) if required_skills is None else set(required_skills)

    model = load_model() if use_semantic else None
    weights = dict(weights or DEFAULT_WEIGHTS)
    if model is None:
        weights["semantic"] = 0
    if not required:
        weights["skills"] = 0
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one usable weight must be above zero")
    weights = {k: v / total for k, v in weights.items()}

    semantic = _semantic(jd, texts, model) if model else [(0.0, [])] * len(texts)
    keywords = _keywords(jd, texts)

    rows = []
    for name, text, (sem, evidence), (kw, terms) in zip(names, texts, semantic, keywords):
        have = extract_skills(text)
        coverage = len(required & have) / len(required) if required else 0.0
        parts = {"skills": coverage, "semantic": sem, "keywords": kw}
        contributions = {k: round(100 * weights[k] * parts[k], 1) for k in weights}
        years = [float(y) for y in YEARS.findall(text) if float(y) <= 40]
        rows.append({
            "candidate": name,
            "score": round(100 * sum(weights[k] * parts[k] for k in weights), 1),
            "contributions": contributions,
            "matched_skills": sorted(required & have),
            "missing_skills": sorted(required - have),
            "other_skills": sorted(have - required),
            "top_terms": terms,
            "evidence": evidence,
            "years_mentioned": max(years, default=None),
            "semantic_used": model is not None,
            "word_count": len(text.split()),
        })
    rows.sort(key=lambda r: (-r["score"], r["candidate"]))
    for position, row in enumerate(rows, 1):
        row["rank"] = position
        row["explanation"] = explain(row)
    return rows


def explain(row: dict) -> str:
    total = len(row["matched_skills"]) + len(row["missing_skills"])
    parts = [f"Score {row['score']}/100."]
    if total:
        parts.append(f"Matches {len(row['matched_skills'])} of {total} required skills"
                     + (f"; no mention of {', '.join(row['missing_skills'])}." if row["missing_skills"] else "."))
    points = ", ".join(f"{k} {v}" for k, v in row["contributions"].items() if v)
    if points:
        parts.append(f"Points: {points}.")
    if row["word_count"] < 15:
        parts.append("Very little text was extracted; check the file by hand (it may be a scan).")
    return " ".join(parts)
