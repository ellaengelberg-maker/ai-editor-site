import os
import json
import io
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import UploadFile, File
from pypdf import PdfReader
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ellaengelberg-maker.github.io",
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")

client = OpenAI(api_key=api_key)

app = FastAPI()

# Allow browser to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EditRequest(BaseModel):
    text: str
    goals: Optional[List[str]] = None


class EditResponse(BaseModel):
    edited_text: str
    structure_feedback: str
    research_question_feedback: str
    contribution_feedback: str
    style_feedback: str
    revision_action_items: str


@app.get("/api/health")
async def health():
    return {"status": "ok"}
@app.post("/api/extract_pdf")
async def extract_pdf(file: UploadFile = File(...)):
    # Basic file validation
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="PDF is too large (max 20MB).")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        parts = []
        for page in reader.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text)
        extracted = "\n\n".join(parts).strip()
   except Exception as e:
    print("OPENAI CALL FAILED:", repr(e))
    raise HTTPException(status_code=500, detail=f"OpenAI API error: {e}")

    if not extracted:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found. If this is a scanned PDF, you'll need OCR.",
        )

    return {"text": extracted}


@app.post("/api/edit", response_model=EditResponse)
async def edit_text(req: EditRequest):
    raw_text = req.text.strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Text is required.")

    # Safety limit: PDFs can be very long
    MAX_CHARS = 12000
    if len(raw_text) > MAX_CHARS:
        raw_text = raw_text[:MAX_CHARS]

    goals_str = ", ".join(req.goals) if req.goals else (
        "grammar, clarity, academic tone, structure, research question clarity, and contribution/economic intuition"
    )

    system_prompt = (
        "You are an expert academic copy editor who works on full-length research papers "
        "for faculty. You improve writing while preserving the author's ideas. "
        "Focus on: grammar, clarity, academic tone, structure, research question clarity, "
        "and literature contribution/economic intuition. Never invent citations or results."
    )

    user_prompt = f"""
The author has asked you to improve their academic paper.

Editing goals: {goals_str}

You must do two things:

1. Produce an edited version of the text that:
   - Fixes grammar and punctuation
   - Improves clarity and conciseness
   - Uses formal academic tone
   - Improves local coherence within paragraphs

2. Analyze the paper and give feedback in the following specific categories:
   - Structure and organization
   - Research question clarity
   - Contribution and economic intuition
   - Style and tone
   - Concrete revision action items

Return your answer in valid JSON with these EXACT keys and no extra text:

{{
  "edited_text": "...",
  "structure_feedback": "...",
  "research_question_feedback": "...",
  "contribution_feedback": "...",
  "style_feedback": "...",
  "revision_action_items": "..."
}}

TEXT TO EDIT:
\"\"\"{raw_text}\"\"\"
"""

    # Call OpenAI
    try:
        completion = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
    except Exception as e:
        print("OPENAI CALL FAILED:", repr(e))
        raise HTTPException(status_code=500, detail=f"OpenAI API error: {e}")

    # Parse JSON (with salvage)
    json_text = completion.choices[0].message.content or ""
    try:
        try:
            data = json.loads(json_text)
        except Exception:
            start = json_text.find("{")
            end = json_text.rfind("}")
            if start != -1 and end != -1 and end > start:
                data = json.loads(json_text[start:end + 1])
            else:
                raise
    except Exception as e:
        print("MODEL JSON PARSE FAILED. Raw model output was:\n", json_text)
        print("JSON PARSE ERROR:", repr(e))
        raise HTTPException(status_code=500, detail=f"Could not parse model JSON: {e}")

    edited = (data.get("edited_text") or "").strip()
    structure = (data.get("structure_feedback") or "").strip()
    rq = (data.get("research_question_feedback") or "").strip()
    contrib = (data.get("contribution_feedback") or "").strip()
    style = (data.get("style_feedback") or "").strip()
    actions = (data.get("revision_action_items") or "").strip()

    if not edited:
        raise HTTPException(status_code=500, detail="Model did not return edited_text.")

    return EditResponse(
        edited_text=edited,
        structure_feedback=structure,
        research_question_feedback=rq,
        contribution_feedback=contrib,
        style_feedback=style,
        revision_action_items=actions,
    )
