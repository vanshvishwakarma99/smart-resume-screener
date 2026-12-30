# Smart Resume Screening and Candidate Ranking Tool

Ranks resumes (PDF, DOCX, TXT) against a job description and explains each score.

**Stack:** Python, scikit-learn (TF-IDF), Sentence Transformers, Streamlit, FastAPI, SQLite

## How scoring works
| Part | Default weight | Method |
|---|---|---|
| Skills | 45% | Share of required skills found in the resume |
| Semantic | 35% | Each job description line matched to its closest resume line (`all-MiniLM-L6-v2`) |
| Keywords | 20% | TF-IDF cosine similarity |

If the model cannot load, the other weights are rescaled and the app shows a warning.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
API: `uvicorn api:app --reload`, then open http://127.0.0.1:8000/docs  
Tests and notebook: `pip install -r requirements-dev.txt matplotlib`, then `python -m pytest` or `jupyter notebook notebooks/resume_screening.ipynb`

## Deploy on Streamlit Community Cloud
1. Push this project to a GitHub repository.
2. Sign in at https://share.streamlit.io with GitHub.
3. Click **Create app**, then choose that you already have an app.
4. Select the repository, branch `main`, main file path `app.py`.
5. Under **Advanced settings**, choose Python 3.12, then save and deploy.
6. Open the app, turn on **Use sample data** and click **Rank candidates**.

The first build is slow because PyTorch is large. If it fails on size or memory, add these two lines at the top of `requirements.txt` to use the CPU build, then push again:
```
--extra-index-url https://download.pytorch.org/whl/cpu
torch
```
Only `app.py` is deployed there. The FastAPI service needs a separate host, and its SQLite history may be lost when a host restarts.

## Limitations
- A screening aid only. A person should make every hiring decision.
- Skills come from a fixed list in `screener/skills.py`.
- Scanned PDFs need OCR, which is not included.
- Emails, phone numbers and links are removed before scoring. Names and other personal details are not, so this does not remove bias.
- The API has no login. Do not expose it publicly with real resumes.
- The sample candidates are fictional and too few to measure accuracy.
