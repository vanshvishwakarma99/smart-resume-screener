"""Streamlit UI:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from screener.parsing import SUPPORTED, extract_text
from screener.ranker import DEFAULT_WEIGHTS, load_model, rank
from screener.skills import SKILLS, extract_skills

DATA = Path(__file__).parent / "data"
ICON = str(Path(__file__).parent / "assets" / "icon.png")

st.set_page_config(page_title="Resume Screener", page_icon=ICON, layout="wide")
st.logo(ICON, size="large")


@st.cache_resource(show_spinner="Loading language model (first run only)...")
def model_ready() -> bool:
    return load_model() is not None


st.title("Smart Resume Screening and Candidate Ranking")
st.caption("A screening aid. Read the resumes and the evidence before making any decision.")

use_sample = st.toggle("Use sample data (fictional candidates)", value=False)
sample_jd = (DATA / "job_description.txt").read_text(encoding="utf-8") if use_sample else ""
jd = st.text_area("Job description", value=sample_jd, height=220, key=f"jd_{use_sample}")
uploads = [] if use_sample else st.file_uploader(
    "Resumes (PDF, DOCX, TXT)", type=list(SUPPORTED), accept_multiple_files=True)

with st.sidebar:
    st.header("Scoring")
    weights = {k: st.slider(f"{k.title()} weight", 0.0, 1.0, v, 0.05) for k, v in DEFAULT_WEIGHTS.items()}
    detected = sorted(extract_skills(jd))
    required = st.multiselect("Required skills", list(SKILLS), default=detected,
                              key=f"skills_{'_'.join(detected)}")

if st.button("Rank candidates", type="primary"):
    st.session_state.pop("rows", None)
    resumes, problems = {}, []
    if use_sample:
        resumes = {p.name: p.read_text(encoding="utf-8") for p in sorted((DATA / "resumes").glob("*.txt"))}
    for number, file in enumerate(uploads or [], 1):
        label = file.name if file.name not in resumes else f"{number}_{file.name}"
        try:
            text = extract_text(file.name, file.getvalue())
            if not text.strip():
                raise ValueError("no text found (scanned image?)")
            resumes[label] = text
        except Exception as error:
            problems.append(f"{file.name}: {error}")
    for problem in problems:
        st.warning(f"Skipped {problem}")
    try:
        ready = model_ready()
        with st.spinner("Scoring..."):
            st.session_state["rows"] = rank(jd, resumes, weights, set(required), use_semantic=ready)
    except ValueError as error:
        st.error(str(error))

rows = st.session_state.get("rows")
if rows:
    if not rows[0]["semantic_used"]:
        st.warning("The semantic model could not be loaded. Scores use skills and TF-IDF keywords only.")
    table = pd.DataFrame([{
        "Rank": r["rank"], "Candidate": r["candidate"], "Score": r["score"],
        "Matched": ", ".join(r["matched_skills"]), "Missing": ", ".join(r["missing_skills"]),
    } for r in rows])
    st.dataframe(table, hide_index=True, width="stretch")
    st.bar_chart(pd.DataFrame([r["contributions"] for r in rows],
                              index=[r["candidate"] for r in rows]), horizontal=True)
    # Neutralise cells that a spreadsheet would run as formulas.
    safe = table.map(lambda v: f"'{v}" if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
    st.download_button("Download CSV", safe.to_csv(index=False), "ranking.csv", "text/csv")

    st.subheader("Why each candidate got this score")
    for r in rows:
        with st.expander(f"#{r['rank']}  {r['candidate']}  ({r['score']})"):
            st.text(r["explanation"])
            st.text("Shared keywords: " + (", ".join(r["top_terms"]) or "none"))
            if r["years_mentioned"] is not None:
                st.text(f"Largest 'N years' figure in the text: {r['years_mentioned']} (not scored)")
            for e in r["evidence"]:
                st.text(f"Requirement: {e['requirement']}\nResume:      {e['resume_line']}\n"
                        f"Similarity:  {e['similarity']}")
