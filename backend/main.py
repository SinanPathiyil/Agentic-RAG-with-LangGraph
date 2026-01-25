from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn
import os
from typing import List
from ingestion import process_pdf, ingest_to_weaviate
from agent import run_agent

app = FastAPI(title="Agentic RAG API")

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    sub_questions: List[str]
    context_used: List[str]

@app.get("/")
async def root():
    return {"message": "Agentic RAG API is running"}

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    # Use the documents folder at project root, not in backend
    documents_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "documents")
    file_path = os.path.join(documents_dir, file.filename)
    os.makedirs(documents_dir, exist_ok=True)
    
    with open(file_path, "wb") as f:
        f.write(await file.read())
    
    try:
        docs = process_pdf(file_path)
        ingest_to_weaviate(docs)
        return {"message": f"Successfully ingested {file.filename}", "chunks": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query_system(request: QueryRequest):
    try:
        result = run_agent(request.query)
        return QueryResponse(
            answer=result["answer"],
            sub_questions=result["sub_questions"],
            context_used=result["retrieved_contexts"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
