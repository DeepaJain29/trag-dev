import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_FILE = BASE_DIR / "data" / "documents.json"
GENERATED_TESTSET_FILE = BASE_DIR / "eval" / "generated_test_cases.json"
load_dotenv(BASE_DIR / ".env")

DOCUMENT_ID = os.getenv("TRAG_EVAL_DOCUMENT_ID", "").strip() or None
MAX_SOURCE_PAGES = int(os.getenv("TRAG_EVAL_SOURCE_PAGES", "12"))


class GeneratedTestCase(BaseModel):
    question: str = Field(description="Question grounded in the selected PDF.")
    ground_truth: str = Field(description="Answer directly supported by the selected PDF.")


class GeneratedTestSet(BaseModel):
    test_cases: list[GeneratedTestCase] = Field(
        description="List of generated evaluation question-answer pairs."
    )


def load_document_record() -> dict:
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {METADATA_FILE}. Upload a PDF through the app first."
        )

    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if not metadata:
        raise ValueError("No indexed PDFs found. Upload a PDF first.")

    if DOCUMENT_ID:
        if DOCUMENT_ID not in metadata:
            raise ValueError(
                f"Document ID '{DOCUMENT_ID}' was not found in {METADATA_FILE.name}."
            )
        return metadata[DOCUMENT_ID]

    return next(iter(metadata.values()))


def build_source_text(pdf_path: Path) -> str:
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    return "\n".join(page.page_content for page in pages[:MAX_SOURCE_PAGES])


def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing in trag-dev/.env")

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.1,
        google_api_key=api_key,
        max_retries=2,
    )


def generate_test_cases(save_to_file: bool = True) -> tuple[dict, list[dict]]:
    document = load_document_record()
    pdf_path = Path(document["stored_path"])
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Indexed PDF file does not exist at {pdf_path}. Re-upload the PDF first."
        )

    source_text = build_source_text(pdf_path)
    llm = get_llm().with_structured_output(GeneratedTestSet)

    prompt = (
        "You are creating an evaluation test set for a trustworthy RAG system.\n"
        "Read the PDF text below and generate 10 high-quality question and ground_truth pairs.\n"
        "Rules:\n"
        "- Use only information supported by the text.\n"
        "- Make questions specific, factual, and diverse.\n"
        "- Ground truths should be concise and directly answer the question.\n"
        "- Do not invent facts outside the text.\n\n"
        f"PDF text:\n{source_text}"
    )

    result = llm.invoke(prompt)
    test_cases = [item.model_dump() for item in result.test_cases]

    payload = {
        "document": {
            "document_id": document["document_id"],
            "filename": document["filename"],
        },
        "test_cases": test_cases,
    }

    if save_to_file:
        GENERATED_TESTSET_FILE.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    return document, test_cases


def main() -> None:
    document, test_cases = generate_test_cases(save_to_file=True)

    print(f"Using document: {document['filename']}")
    print(f"Saved test cases to: {GENERATED_TESTSET_FILE}")
    print("\nGenerated test cases:\n")
    print(json.dumps(test_cases, indent=2))


if __name__ == "__main__":
    main()
