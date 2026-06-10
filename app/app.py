import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_BASE_URL = os.getenv("TRAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


def api_url(path: str) -> str:
    return f"{API_BASE_URL}{path}"


def fetch_documents() -> list[dict]:
    response = requests.get(api_url("/documents"), timeout=30)
    response.raise_for_status()
    return response.json()["documents"]


def upload_document(file_bytes: bytes, filename: str, force_rebuild: bool) -> dict:
    files = {"file": (filename, file_bytes, "application/pdf")}
    data = {"force_rebuild": str(force_rebuild).lower()}
    response = requests.post(api_url("/upload_document"), files=files, data=data, timeout=300)
    response.raise_for_status()
    return response.json()


def query_document(question: str, document_id: str, top_k: int) -> dict:
    payload = {"question": question, "document_id": document_id, "top_k": top_k}
    response = requests.post(api_url("/query"), json=payload, timeout=300)
    response.raise_for_status()
    return response.json()


def document_label(document: dict) -> str:
    return f"{document['filename']} | {document['chunk_count']} chunks"


def main() -> None:
    st.set_page_config(page_title="TRAG Demo", layout="wide")
    st.title("TRAG: Trustworthy RAG & Hallucination Detection")
    st.write(
        "Upload a PDF, ask a question, and review a verification score, hallucination checks, and exact source quotes."
    )

    if "selected_document_id" not in st.session_state:
        st.session_state["selected_document_id"] = None

    st.sidebar.header("Backend")
    st.sidebar.write(f"API URL: `{API_BASE_URL}`")

    try:
        documents = fetch_documents()
        st.sidebar.success("Backend connected")
    except Exception as exc:
        documents = []
        st.sidebar.error("Backend not reachable")
        st.error(
            "Could not connect to the FastAPI backend. Start it first with "
            "`python -m uvicorn api.main:app --reload --port 8000`.\n\n"
            f"Details: {exc}"
        )
        return

    if documents and st.session_state["selected_document_id"] is None:
        st.session_state["selected_document_id"] = documents[0]["document_id"]

    left_col, right_col = st.columns([1, 1.4])

    with left_col:
        st.subheader("1. Upload PDF")
        pdf_file = st.file_uploader("Choose a PDF", type=["pdf"])
        force_rebuild = st.checkbox(
            "Force rebuild embeddings",
            help="Turn this on only if you want to rebuild embeddings for the same PDF again.",
        )

        if st.button("Upload document", use_container_width=True):
            if not pdf_file:
                st.error("Please choose a PDF file first.")
            else:
                try:
                    with st.spinner("Uploading and indexing PDF..."):
                        result = upload_document(pdf_file.getvalue(), pdf_file.name, force_rebuild)

                    document = result["document"]
                    st.session_state["selected_document_id"] = document["document_id"]

                    if result["reused_embeddings"]:
                        st.info(result["message"])
                    else:
                        st.success(result["message"])

                    documents = fetch_documents()
                    st.write(f"Filename: `{document['filename']}`")
                    st.write(f"Chunks: `{document['chunk_count']}`")
                    st.write(f"Pages: `{document['page_count']}`")
                except requests.HTTPError as exc:
                    detail = exc.response.json().get("detail", str(exc))
                    st.error(f"Upload failed: {detail}")
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

        st.subheader("Saved PDFs")
        if not documents:
            st.info("No PDF has been ingested yet.")
        else:
            selected_id = st.selectbox(
                "Choose a document to query",
                options=[doc["document_id"] for doc in documents],
                index=next(
                    (
                        idx
                        for idx, doc in enumerate(documents)
                        if doc["document_id"] == st.session_state["selected_document_id"]
                    ),
                    0,
                ),
                format_func=lambda doc_id: document_label(
                    next(doc for doc in documents if doc["document_id"] == doc_id)
                ),
            )
            st.session_state["selected_document_id"] = selected_id

            selected_document = next(
                doc for doc in documents if doc["document_id"] == st.session_state["selected_document_id"]
            )
            st.caption(f"Last indexed: {selected_document['last_indexed_at']}")

    with right_col:
        st.subheader("2. Ask question")
        question = st.text_area(
            "Question",
            height=180,
            placeholder="What does this PDF say about the approval process?",
        )
        top_k = st.slider("Retrieved chunks", min_value=2, max_value=6, value=4)

        if st.button("Run trustworthy query", type="primary", use_container_width=True):
            if not documents:
                st.error("Upload a PDF first.")
            elif not st.session_state["selected_document_id"]:
                st.error("Please choose a document.")
            elif not question.strip():
                st.error("Please enter a question.")
            else:
                try:
                    with st.spinner("Generating answer and running verification..."):
                        result = query_document(
                            question=question.strip(),
                            document_id=st.session_state["selected_document_id"],
                            top_k=top_k,
                        )

                    st.success("Query complete")
                    st.metric("Confidence score", f"{result['confidence_score']}/100")

                    st.markdown("**Final answer**")
                    st.write(result["final_answer"])

                    st.markdown("**Initial answer**")
                    st.write(result["initial_answer"])

                    st.markdown("**Verification summary**")
                    st.write(result["verification_explanation"])

                    st.markdown("**Hallucinations detected**")
                    if result["hallucinations_detected"]:
                        for item in result["hallucinations_detected"]:
                            st.write(f"- {item}")
                    else:
                        st.write("No unsupported claims were flagged.")

                    st.markdown("**Exact source quotes**")
                    for quote in result["source_quotes"]:
                        with st.expander(
                            f"Quote {quote['quote_id']} | {quote['source_file']} | page {quote['page_number']}"
                        ):
                            st.write(quote["quote"])
                except requests.HTTPError as exc:
                    detail = exc.response.json().get("detail", str(exc))
                    st.error(f"Query failed: {detail}")
                except Exception as exc:
                    st.error(f"Query failed: {exc}")


if __name__ == "__main__":
    main()
