import numpy as np
import pytest

from screener import db, ranker
from screener.parsing import extract_text, redact
from screener.skills import extract_skills

JD = "Python and SQL developer with FastAPI and NLP experience"
RESUMES = {"good": "Python SQL FastAPI NLP projects built for text analysis",
           "weak": "Graphic designer skilled in posters and branding work"}


def test_ranking_order_and_explanation():
    rows = ranker.rank(JD, RESUMES, use_semantic=False)
    assert [r["candidate"] for r in rows] == ["good", "weak"]
    assert rows[1]["missing_skills"] == ["FastAPI", "NLP", "Python", "SQL"]
    assert abs(sum(rows[0]["contributions"].values()) - rows[0]["score"]) < 0.2


def test_skill_boundaries():
    assert extract_skills("JavaScript and GitHub") == {"JavaScript"}
    assert extract_skills("Java, C++, Git.") == {"Java", "C++", "Git"}


def test_redaction():
    out = redact("a.b@mail.com +91 98765 43210 https://x.dev Python")
    assert out.split() == ["Python"]


def test_empty_input_and_bad_file():
    with pytest.raises(ValueError):
        ranker.rank(" ", RESUMES, use_semantic=False)
    with pytest.raises(ValueError):
        extract_text("a.exe", b"x")


def test_semantic_path_with_stand_in_model(monkeypatch):
    class Fake:  # exercises the maths without downloading a model
        def encode(self, texts, normalize_embeddings=True):
            v = np.array([[t.lower().count("python") + 0.1, 1.0] for t in texts])
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    monkeypatch.setattr(ranker, "load_model", lambda: Fake())
    rows = ranker.rank(JD, RESUMES)
    assert rows[0]["semantic_used"] and rows[0]["evidence"]
    assert 0 <= rows[0]["score"] <= 100


def test_history(tmp_path):
    path = str(tmp_path / "t.db")
    db.save_run("Dev", ranker.rank(JD, RESUMES, use_semantic=False), path)
    assert [r["candidate"] for r in db.history(path)] == ["good", "weak"]
