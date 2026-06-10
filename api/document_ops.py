import json
import os
import re
import time
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
METADATA_FILE = DATA_DIR / "documents.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv(BASE_DIR / ".env")


class VerificationResult(BaseModel):
    factual_consistency_score: int = Field(
        description="Score from 0 to 100 showing how well the answer matches the retrieved context.",
        ge=0,
        le=100,
    )
    hallucinations_detected: list[str] = Field(
        description="Claims in the initial answer that are unsupported or misleading."
    )
    corrected_answer: str = Field(
        description="Final answer corrected to stay faithful to the retrieved context."
    )
    explanation: str = Field(
        description="Short explanation of why the score was assigned."
    )


class GeneratedAnswer(BaseModel):
    answer: str = Field(description="Answer based only on the retrieved context.")


def ensure_storage() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", filename.strip())
    return cleaned or "document.pdf"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_documents_metadata() -> dict[str, dict[str, Any]]:
    ensure_storage()
    if not METADATA_FILE.exists():
        return {}

    try:
        return json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_documents_metadata(metadata: dict[str, dict[str, Any]]) -> None:
    ensure_storage()
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_document_id(file_bytes: bytes) -> str:
    return sha256(file_bytes).hexdigest()


def build_collection_name(document_id: str) -> str:
    return f"trag_{document_id[:24]}"


def build_storage_path(document_id: str, filename: str) -> Path:
    suffix = Path(filename).suffix.lower() or ".pdf"
    return UPLOADS_DIR / f"{document_id}{suffix}"


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.PersistentClient:
    ensure_storage()
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing in the trag-dev .env file.")

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.1,
        max_retries=2,
        google_api_key=api_key,
    )


def get_vectorstore(collection_name: str) -> Chroma:
    ensure_storage()
    return Chroma(
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings(),
    )


def collection_exists(collection_name: str) -> bool:
    client = get_chroma_client()
    try:
        collections = client.list_collections()
        for collection in collections:
            name = collection.name if hasattr(collection, "name") else str(collection)
            if name == collection_name:
                return True
    except Exception:
        try:
            client.get_collection(collection_name)
            return True
        except Exception:
            return False

    return False


def delete_existing_collection(collection_name: str) -> None:
    if not collection_exists(collection_name):
        return

    client = get_chroma_client()
    client.delete_collection(collection_name)

    if collection_exists(collection_name):
        raise RuntimeError(
            f"Could not clean up the existing Chroma collection '{collection_name}' before rebuild."
        )


def list_documents() -> list[dict[str, Any]]:
    metadata = load_documents_metadata()
    documents = list(metadata.values())
    documents.sort(key=lambda item: item.get("last_indexed_at", ""), reverse=True)
    return documents


def ingest_pdf(file_bytes: bytes, filename: str, force_rebuild: bool = False) -> dict[str, Any]:
    ensure_storage()

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    document_id = build_document_id(file_bytes)
    metadata = load_documents_metadata()
    existing_doc = metadata.get(document_id)

    if existing_doc and not force_rebuild:
        return {
            "status": "skipped",
            "message": "Embeddings already exist for this PDF. Reused existing ChromaDB collection.",
            "document": existing_doc,
            "reused_embeddings": True,
        }

    safe_filename = sanitize_filename(filename)
    stored_path = build_storage_path(document_id, safe_filename)
    stored_path.write_bytes(file_bytes)

    collection_name = build_collection_name(document_id)
    if force_rebuild:
        delete_existing_collection(collection_name)

    loader = PyPDFLoader(str(stored_path))
    raw_docs = loader.load()
    if not raw_docs:
        raise ValueError("No text could be extracted from the PDF.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(raw_docs)
    if not chunks:
        raise ValueError("The PDF was loaded, but no chunks were created.")

    for chunk in chunks:
        page_number = int(chunk.metadata.get("page", 0)) + 1
        chunk.metadata["document_id"] = document_id
        chunk.metadata["source_file"] = safe_filename
        chunk.metadata["page_number"] = page_number

    vectorstore = get_vectorstore(collection_name)
    chunk_ids = [f"{document_id}-{index}" for index in range(len(chunks))]
    vectorstore.add_documents(chunks, ids=chunk_ids)
    if hasattr(vectorstore, "persist"):
        vectorstore.persist()

    doc_record = {
        "document_id": document_id,
        "filename": safe_filename,
        "stored_path": str(stored_path),
        "collection_name": collection_name,
        "chunk_count": len(chunks),
        "page_count": len(raw_docs),
        "last_indexed_at": now_iso(),
    }
    metadata[document_id] = doc_record
    save_documents_metadata(metadata)

    return {
        "status": "indexed" if not existing_doc else "rebuilt",
        "message": "PDF indexed successfully." if not existing_doc else "PDF embeddings rebuilt successfully.",
        "document": doc_record,
        "reused_embeddings": False,
    }


def format_docs(docs: list[Any]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def trim_quote(text: str, max_chars: int = 700) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


def invoke_with_retry(chain: Any, payload: dict[str, Any], retries: int = 3, base_delay: int = 4) -> Any:
    last_error = None

    for attempt in range(1, retries + 1):
        try:
            return chain.invoke(payload)
        except Exception as exc:
            last_error = exc
            if attempt == retries:
                break

            time.sleep(base_delay * attempt)

    raise RuntimeError(f"LLM invocation failed after {retries} attempts: {last_error}") from last_error


def run_initial_generation(question: str, docs: list[Any]) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful RAG assistant. Answer the user's question using only the retrieved PDF context. "
                "If the context is not enough, say so clearly and do not invent details. "
                "Keep the answer concise and factual.\n\n"
                "Retrieved context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    structured_llm = get_llm().with_structured_output(GeneratedAnswer)
    chain = prompt | structured_llm
    result = invoke_with_retry(
        chain,
        {"context": format_docs(docs), "question": question},
    )
    return result.answer


def run_verification(question: str, docs: list[Any], initial_answer: str) -> VerificationResult:
    verifier_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a verification judge for a trustworthy RAG system.\n"
                "Compare the initial answer against the retrieved context only.\n"
                "Return a strict factual consistency score from 0 to 100.\n"
                "List unsupported or weak claims as hallucinations_detected.\n"
                "If needed, rewrite the answer so it stays faithful to the context.\n"
                "Do not use outside knowledge.",
            ),
            (
                "human",
                "Question:\n{question}\n\n"
                "Initial answer:\n{initial_answer}\n\n"
                "Retrieved context:\n{context}",
            ),
        ]
    )

    structured_llm = get_llm().with_structured_output(VerificationResult)
    chain = verifier_prompt | structured_llm
    return invoke_with_retry(
        chain,
        {
            "question": question,
            "initial_answer": initial_answer,
            "context": format_docs(docs),
        },
    )


def query_document(question: str, document_id: str, top_k: int = 4) -> dict[str, Any]:
    metadata = load_documents_metadata()
    document = metadata.get(document_id)
    if not document:
        raise ValueError("Document not found. Please upload the PDF first.")

    vectorstore = get_vectorstore(document["collection_name"])
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": top_k, "fetch_k": max(top_k * 3, 10)},
    )
    docs = retriever.invoke(question)
    if not docs:
        raise ValueError("No relevant context was found for this document.")

    initial_answer = run_initial_generation(question, docs)
    try:
        verification = run_verification(question, docs, initial_answer)
    except Exception as exc:
        verification = VerificationResult(
            factual_consistency_score=0,
            hallucinations_detected=[
                f"Verification step could not complete reliably: {exc}"
            ],
            corrected_answer=initial_answer,
            explanation=(
                "The initial answer was returned because the verification layer failed after retries. "
                "Treat this response as unverified."
            ),
        )

    source_quotes = []
    for index, doc in enumerate(docs, start=1):
        source_quotes.append(
            {
                "quote_id": index,
                "source_file": doc.metadata.get("source_file", document["filename"]),
                "page_number": doc.metadata.get("page_number", doc.metadata.get("page", 0)),
                "quote": trim_quote(doc.page_content),
            }
        )

    return {
        "document": {
            "document_id": document["document_id"],
            "filename": document["filename"],
        },
        "question": question,
        "initial_answer": initial_answer,
        "final_answer": verification.corrected_answer,
        "confidence_score": verification.factual_consistency_score,
        "hallucinations_detected": verification.hallucinations_detected,
        "verification_explanation": verification.explanation,
        "source_quotes": source_quotes,
    }
