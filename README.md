# TRAG-Dev

TRAG stands for Trustworthy Retrieval-Augmented Generation.

This project is a beginner-friendly PDF RAG app with a verification layer. You upload a PDF, ask a question, get an answer, and also see how confident the system is that the answer stays grounded in the source.

## Features

- FastAPI backend for upload and query APIs
- Streamlit frontend for PDF upload and question answering
- Hugging Face embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Gemini chat model with `gemini-2.5-flash`
- Local ChromaDB persistence
- Reuse of embeddings for the same PDF using a file hash
- Optional force rebuild of embeddings
- Verification layer that returns:
  - corrected answer
  - confidence score
  - hallucinations detected
  - verification explanation
  - exact source quotes
- Evaluation flow for generating test cases and running RAGAS

## Project structure

```text
trag-dev/
├── api/
│   ├── __init__.py
│   ├── document_ops.py
│   └── main.py
├── app/
│   └── app.py
├── eval/
│   ├── __init__.py
│   ├── generate_testset.py
│   └── run_ragas_eval.py
├── data/                  # created locally at runtime, not committed
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Environment setup

Create a `.env` file in the root folder by copying `.env.example`.

Example:

```env
GOOGLE_API_KEY="your_google_api_key_here"
TRAG_API_URL="http://127.0.0.1:8000"
TRAG_EVAL_DOCUMENT_ID=""
TRAG_AUTO_GENERATE_TESTSET="true"
TRAG_EVAL_REQUEST_DELAY="5"
TRAG_EVAL_REQUEST_RETRIES="3"
TRAG_EVAL_SOURCE_PAGES="12"
```

Notes:

- `TRAG_API_URL` is optional for the Streamlit app and eval scripts.
- `TRAG_EVAL_DOCUMENT_ID` is optional. If empty, the first indexed document is used.
- `TRAG_AUTO_GENERATE_TESTSET=true` makes evaluation generate fresh test cases automatically before scoring.

## Installation

```powershell
cd c:\Users\Anjani Singh\Desktop\Deepa\LangChain\trag-dev
python -m venv venv
.\venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run the backend

```powershell
python -m uvicorn api.main:app --reload --port 8000
```

## Run the frontend

Open a second terminal:

```powershell
cd c:\Users\Anjani Singh\Desktop\Deepa\LangChain\trag-dev
.\venv\Scripts\activate
python -m streamlit run app/app.py
```

## How the app works

### 1. Upload a PDF

- The PDF is parsed with `PyPDFLoader`
- text is chunked with LangChain text splitters
- embeddings are created with Hugging Face
- chunks are stored in ChromaDB

### 2. Reuse or rebuild embeddings

- The app hashes the PDF content
- if the same PDF is uploaded again, embeddings are reused
- if you check `Force rebuild embeddings`, old vectors are deleted and fresh ones are created

### 3. Ask a question

- retrieval gets the most relevant chunks from the selected PDF
- Gemini creates an initial answer
- Gemini runs a second verification step
- the app displays the verified final answer and source quotes

## API endpoints

- `GET /health`
- `GET /documents`
- `POST /upload_document`
- `POST /query`

## Evaluation

### Generate test cases only

```powershell
python eval/generate_testset.py
```

This reads the indexed PDF and saves generated question-answer pairs to:

`eval/generated_test_cases.json`

### Run evaluation

```powershell
python eval/run_ragas_eval.py
```

This can:

- generate test cases automatically
- query the backend for answers
- run RAGAS metrics
- save results to `eval/trag_evaluation_results.csv`

## GitHub-ready files

This repo includes:

- `.gitignore` to avoid committing `venv`, `.env`, `data`, caches, and generated eval files
- `.env.example` so others know which environment variables are needed

## Notes

- The `data/` folder is local runtime data and should not be committed
- The project uses free-tier-friendly Gemini + Hugging Face setup
- If evaluation hits rate limits, increase:
  - `TRAG_EVAL_REQUEST_DELAY`
  - `TRAG_EVAL_REQUEST_RETRIES`
