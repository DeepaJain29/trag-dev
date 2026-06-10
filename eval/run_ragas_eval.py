import json
import os
import sys
import time
from pathlib import Path

import requests
from datasets import Dataset
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics.collections import answer_relevancy, context_precision, faithfulness

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from generate_testset import GENERATED_TESTSET_FILE, generate_test_cases, load_document_record

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_BASE_URL = os.getenv("TRAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_URL = f"{API_BASE_URL}/query"
AUTO_GENERATE_TESTSET = os.getenv("TRAG_AUTO_GENERATE_TESTSET", "true").lower() == "true"
REQUEST_DELAY_SECONDS = int(os.getenv("TRAG_EVAL_REQUEST_DELAY", "5"))
REQUEST_RETRIES = int(os.getenv("TRAG_EVAL_REQUEST_RETRIES", "3"))

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing. Evaluation requires an LLM judge.")

evaluator_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=API_KEY,
    temperature=0.0,
)
evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def load_or_generate_test_cases() -> tuple[dict, list[dict]]:
    if AUTO_GENERATE_TESTSET or not GENERATED_TESTSET_FILE.exists():
        return generate_test_cases(save_to_file=True)

    payload = json.loads(GENERATED_TESTSET_FILE.read_text(encoding="utf-8"))
    document = load_document_record()
    return document, payload["test_cases"]


def query_backend_with_retry(payload: dict, question: str) -> dict:
    last_error = None

    for attempt in range(1, REQUEST_RETRIES + 1):
        try:
            response = requests.post(API_URL, json=payload, timeout=180)
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as exc:
            detail = ""
            try:
                detail = exc.response.json().get("detail", "")
            except Exception:
                detail = exc.response.text if exc.response is not None else str(exc)

            last_error = RuntimeError(
                f"HTTP {exc.response.status_code if exc.response is not None else 'unknown'}: {detail}"
            )
        except Exception as exc:
            last_error = exc

        if attempt < REQUEST_RETRIES:
            print(
                f"Retrying question after failure ({attempt}/{REQUEST_RETRIES - 1}): {question}"
            )
            time.sleep(REQUEST_DELAY_SECONDS * attempt)

    raise RuntimeError(f"Backend query failed for '{question}': {last_error}") from last_error


def run_evaluation() -> None:
    document, test_cases = load_or_generate_test_cases()
    document_id = document["document_id"]

    data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    print(f"Starting TRAG evaluation for: {document['filename']}")
    print(f"Document ID: {document_id}")
    print(f"Using {len(test_cases)} generated test case(s)")
    print("-" * 50)

    for case in test_cases:
        print(f"Querying: {case['question']}")
        payload = {
            "question": case["question"],
            "document_id": document_id,
            "top_k": 4,
        }

        try:
            result = query_backend_with_retry(payload, case["question"])
            data["question"].append(case["question"])
            data["ground_truth"].append(case["ground_truth"])
            data["answer"].append(result["final_answer"])
            data["contexts"].append([quote["quote"] for quote in result["source_quotes"]])
            time.sleep(REQUEST_DELAY_SECONDS)
        except Exception as exc:
            print(f"Failed to query backend for question '{case['question']}': {exc}")
            return

    dataset = Dataset.from_dict(data)

    print("-" * 50)
    print("Running Ragas evaluation...")

    evaluation_result = evaluate(
        dataset,
        metrics=[context_precision, faithfulness, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    output_path = BASE_DIR / "eval" / "trag_evaluation_results.csv"
    evaluation_result.to_pandas().to_csv(output_path, index=False)

    print("-" * 50)
    print("Evaluation complete")
    print(f"Generated test set saved to: {GENERATED_TESTSET_FILE}")
    print(f"Results saved to: {output_path}")
    print("\nAggregate system scores:")
    print(evaluation_result)


if __name__ == "__main__":
    run_evaluation()
