"""REST API:  uvicorn api:app --reload   then open /docs"""
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from screener import db
from screener.parsing import extract_text
from screener.ranker import rank

app = FastAPI(title="Resume Screener API")
MAX_BYTES = 5 * 1024 * 1024


@app.post("/rank")
def rank_resumes(job_description: str = Form(...), job_title: str = Form("Untitled role"),
                 files: list[UploadFile] = File(...)):
    resumes = {}
    for number, file in enumerate(files, 1):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{file.filename} is larger than 5 MB")
        try:
            text = extract_text(file.filename, data)
        except Exception as error:
            raise HTTPException(400, f"{file.filename}: {error}")
        if not text.strip():
            raise HTTPException(400, f"{file.filename}: no text found")
        label = file.filename if file.filename not in resumes else f"{number}_{file.filename}"
        resumes[label] = text
    try:
        rows = rank(job_description, resumes)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"run_id": db.save_run(job_title, rows), "results": rows}


@app.get("/history")
def get_history():
    return db.history()
