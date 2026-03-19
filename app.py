from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import PyPDF2
import io
import re
import asyncio
from typing import Optional
from function import chromaAdd, rdRAG

app = FastAPI(title="REST Descripto RAG", version="2.0.0")


# ── /extract_text ──────────────────────────────────────────────────────────────
@app.post("/extract_text")
async def extract_text(request: Request):
    form = await request.form()
    event = form.get("event", "default_event")

    extracted_texts = ""

    for key, value in form.multi_items():
        if key == "event":
            continue

        # value is an UploadFile if it's a file field
        if hasattr(value, "filename") and value.filename:
            filename = value.filename.lower()
            contents = await value.read()

            if filename.endswith(".pdf"):
                try:
                    pdf_reader = PyPDF2.PdfReader(io.BytesIO(contents))
                    text = " ".join(
                        page.extract_text()
                        for page in pdf_reader.pages
                        if page.extract_text()
                    )
                    cleaned_text = re.sub(r"\s+", " ", text).strip()
                    extracted_texts += f"{value.filename}: {cleaned_text} "
                except Exception as e:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Failed to process {value.filename}: {str(e)}",
                    )
            else:
                # Non-PDF file — skip silently
                extracted_texts += f"{value.filename}: [non-PDF skipped] "
        else:
            # Plain text form field (not 'event') — include its value
            extracted_texts += f"{key}: {value} "

    if not extracted_texts.strip():
        raise HTTPException(status_code=400, detail="No processable content found.")

    await asyncio.to_thread(chromaAdd, extracted_texts.strip(), event)

    return JSONResponse(content={
        "message": "Files received and processed successfully.",
        "event": event,
        "chunks_added": True,
    })



# ── /prompt ────────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    input: str
    event: Optional[str] = None  # Optionally scope query to a specific event


@app.post("/prompt")
async def post_data(data: QueryRequest):
    if not data.input:
        raise HTTPException(status_code=400, detail="Invalid input")

    # Run the RAG pipeline off the async event loop (CPU + network bound)
    result = await asyncio.to_thread(rdRAG, data.input, data.event)
    return JSONResponse(content={"response": result})


# ── Health check ───────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=True)
