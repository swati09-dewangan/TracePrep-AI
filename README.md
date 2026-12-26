# TracePrep AI

A RAG-based interview preparation assistant that works from your own documents and shows the evidence it used.

## Why
Generic chatbots can invent project details. TracePrep AI retrieves text from your PDF/TXT files and asks Gemini to answer only from it.

## Features
- **Documents:** upload, duplicate detection (SHA-256) and deletion
- **Ask TracePrep:** chat with source citations
- **Interview Prep:** one question at a time, answer feedback and follow-ups
- **Resume Verification:** Supported, Partially Supported or Not Supported
- **Readiness Analysis:** downloadable qualitative report

## Tech stack
Python 3.13, Streamlit, LangChain, Gemini, ChromaDB, PyPDF, Pydantic

## How it works
1. Text is extracted and split into chunks of up to 1000 characters with 200 overlap.
2. Chunks are embedded with `gemini-embedding-001` and stored in ChromaDB.
3. For a question or claim, the closest chunks are retrieved.
4. Gemini receives them as labelled evidence, and invalid source labels are removed.

Interview questions and the report use up to 30 chunks sampled across documents.

## Project structure
```
app.py                  Streamlit interface
config.py               Settings
.streamlit/config.toml  Theme
src/                    Loading, chunking, storage and AI features
```

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/swati09-dewangan/TracePrep-AI.git
cd TracePrep-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
python -m streamlit run app.py
```
Add your Google API key to `.env`. Never commit that file.

## Limitations
- No OCR for scanned PDFs.
- Citations do not guarantee that an answer is correct.
- A resume used as evidence only repeats your own claims.
- Retrieval and answer accuracy have not been formally measured.
- Single-user local app. Document text is sent to Google's Gemini API.