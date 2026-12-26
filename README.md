# TracePrep AI: Evidence-Grounded Interview & Project Assistant

## Problem
Candidates often struggle to explain their own projects and to back up resume claims. Generic chatbots invent details. TracePrep AI works from your own documents and shows its evidence.

## Features
- PDF/TXT upload with content-hash duplicate detection and deletion
- Question answering with `[S1]` citations
- Interview questions by difficulty and focus
- Resume claim verification (Supported / Partially / Not Supported)
- Qualitative readiness report, with no invented scores

## Stack
Python 3.13, Streamlit, Gemini (`langchain-google-genai`), LangChain, ChromaDB, PyPDF, Pydantic.

## Architecture
```
Upload -> document_loader -> text_splitter -> embeddings -> vector_store (ChromaDB)
Request -> vector_store (search or sample) -> llm_utils (Gemini) -> app.py
           used by rag_pipeline, interview_generator, resume_analyzer, evaluation
```

## Folder structure
```
TracePrep-AI/
├── app.py
├── config.py
├── requirements.txt
├── .env            (you create this)
├── .env.example
├── .gitignore
├── README.md
├── data/.gitkeep
├── chroma_db/
└── src/
    ├── __init__.py
    ├── document_loader.py
    ├── text_splitter.py
    ├── embeddings.py
    ├── vector_store.py
    ├── llm_utils.py
    ├── rag_pipeline.py
    ├── interview_generator.py
    ├── resume_analyzer.py
    └── evaluation.py
```

## How RAG works here
1. Each page is split into chunks of up to 1000 characters with 200 overlap.
2. Each chunk is embedded and stored in ChromaDB with filename, page and document ID.
3. Your question is embedded and the nearest chunks (cosine) are retrieved.
4. Chunks are labelled S1, S2... and sent to Gemini with instructions to use only them.
5. Citations to labels that do not exist are removed, and the chunks are shown.

Interview questions and the report use chunks sampled evenly across documents instead of a search.

## Installation (Windows PowerShell)
```powershell
cd D:\TracePrep-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`

## Environment setup
```powershell
Copy-Item .env.example .env
notepad .env
```
Set `GOOGLE_API_KEY` to your key from Google AI Studio. Skip the copy if you already have a `.env`.

## Run
```powershell
python -m streamlit run app.py
```

## Usage
Upload and process files in **Documents**, then use **Ask TracePrep**, **Interview Prep**, **Resume Verification** or **Readiness Analysis**.

## Limitations
- Scanned PDFs are not supported (no OCR).
- Citations show what was retrieved; they do not prove the model read it correctly. Check important claims.
- The report and question generator see at most 30 sampled chunks.
- A resume used as evidence only shows that you claimed something, not that it is true.
- Uploading an edited file adds a new document; delete the old version.
- Changing the embedding model starts a new collection, so upload your files again.
- Text is sent to Google's API. This is a single-user local app: all sessions share one database.