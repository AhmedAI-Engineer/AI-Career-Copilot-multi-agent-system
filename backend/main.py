"""FastAPI web server wrapping the LangGraph Multi-Agent Career Copilot."""

import os
import sys
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agent import build_graph  # noqa: E402

app = FastAPI(
    title="AI Career Copilot API",
    description="Stateful LangGraph multi-agent resume matcher, cover letter writer, and skill-gap advisor.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "AI Career Copilot API Running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "groq_configured": bool(os.environ.get("GROQ_API_KEY")),
        "model": "llama-3.3-70b-versatile",
    }


def _extract_pdf_bytes(raw_bytes: bytes) -> str:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        reader = PdfReader(tmp_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
    return text


@app.post("/analyze")
async def analyze(
    job_description: str = Form(...),
    resume_text: Optional[str] = Form(None),
    groq_api_key: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    jd = (job_description or "").strip()
    if not jd:
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    extracted_resume = (resume_text or "").strip()
    if resume_file is not None:
        filename = (resume_file.filename or "").lower()
        if not filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported for resume_file.")
        raw_bytes = await resume_file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        try:
            extracted_resume = _extract_pdf_bytes(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc

    if not extracted_resume:
        raise HTTPException(status_code=400, detail="Provide either resume_file (PDF) or non-empty resume_text.")

    prev_key = os.environ.get("GROQ_API_KEY")
    custom_key = (groq_api_key or "").strip()
    if custom_key:
        os.environ["GROQ_API_KEY"] = custom_key

    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=400, detail="GROQ_API_KEY is required on the server or in groq_api_key.")

    try:
        graph = build_graph()
        state = graph.invoke({"resume_text": extracted_resume, "job_description": jd})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent pipeline failed: {exc}") from exc
    finally:
        if custom_key:
            if prev_key is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = prev_key

    score = int(state.get("match_score", 50))
    route = "cover_letter_writer" if score >= 60 else "skill_gap_advisor"
    return {
        "resume_summary": state.get("resume_summary", ""),
        "match_score": score,
        "match_analysis": state.get("match_analysis", ""),
        "route": route,
        "final_output": state.get("final_output", ""),
    }
