import os
import time
import asyncio
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from openai import AsyncOpenAI
from instructor import Mode

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

# --------------------------------------------------
# 1. Load .env
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
RAG_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000/ask")
QUESTION_FIELD = os.getenv("RAG_QUESTION_FIELD", "question")
EMBEDDING_MODEL = os.getenv("EVAL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
EVAL_DEVICE = os.getenv("EVAL_DEVICE", "cpu")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# --------------------------------------------------
# 2. Test questions from the uploaded dental caries PDF
# --------------------------------------------------
TEST_CASES = [
    {
        "question": "What is the main objective of this research?",
        "reference": (
            "The study aims to develop and evaluate a CNN-based model for "
            "diagnosing dental caries from bitewing radiographic images."
        ),
    },
    {
        "question": "Where was the dataset collected and how many original images were used?",
        "reference": (
            "The study used 713 original bitewing images obtained from the "
            "Samin Oral and Maxillofacial Radiology Center in Tehran, Iran."
        ),
    },
    {
        "question": "Explain the image preprocessing pipeline and the number of images produced.",
        "reference": (
            "The 713 original bitewing images were cropped into 1,517 bitewing "
            "images. These were further cropped into 6,032 single-tooth images. "
            "Upper-jaw images were rotated clockwise and separated from lower-jaw "
            "images, and the single-tooth images were resized to 100 by 100 pixels."
        ),
    },
    {
        "question": "How was the dataset divided into training and testing sets?",
        "reference": (
            "The study reports a 70 percent training split containing 4,219 "
            "images and a 30 percent testing split containing 1,813 images."
        ),
    },
    {
        "question": "Which CNN architectures were compared in the study?",
        "reference": "The study compared AlexNet, ResNet50, VGG16, and VGG19.",
    },
    {
        "question": "What hyperparameters were used during model training?",
        "reference": (
            "The study used the Adam optimizer, a learning rate of 9 times "
            "10 to the power of minus 5, 300 epochs, an input size of "
            "100 by 100 by 3, and sparse categorical cross-entropy loss."
        ),
    },
    {
        "question": "Which model achieved the highest accuracy and what was its accuracy?",
        "reference": "VGG19 achieved the highest accuracy, reported as 93.93 percent.",
    },
    {
        "question": "What were the overall precision, sensitivity, specificity, and F1-score of VGG19?",
        "reference": (
            "According to the overall results table, VGG19 achieved 93 percent "
            "precision, 95 percent sensitivity, 96 percent specificity, and "
            "93 percent F1-score."
        ),
    },
    {
        "question": "Which model achieved the highest specificity?",
        "reference": "VGG16 achieved the highest specificity at 97 percent.",
    },
    {
        "question": "Which evaluation metrics were used to compare the CNN models?",
        "reference": (
            "The study used a confusion matrix, accuracy, precision, sensitivity "
            "or recall, specificity, and F1-score."
        ),
    },
    {
        "question": "What is the potential application of the proposed system?",
        "reference": (
            "The proposed system could potentially be developed as a mobile app "
            "or a cloud-based dental diagnosis service and clinical decision "
            "support system."
        ),
    },
]

# --------------------------------------------------
# 3. Initialize Groq evaluator and BGE embeddings
# --------------------------------------------------
groq_client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    timeout=120,
    max_retries=2,
)

evaluator_llm = llm_factory(
    model=GROQ_MODEL,
    provider="openai",
    client=groq_client,
    adapter="instructor",
    mode=Mode.MD_JSON,
    temperature=0,
)

evaluator_embeddings = HuggingFaceEmbeddings(
    model=EMBEDDING_MODEL,
    device=EVAL_DEVICE,
    normalize_embeddings=True,
)

# --------------------------------------------------
# 4. RAGAS metrics
# --------------------------------------------------
metrics = {
    "faithfulness": Faithfulness(llm=evaluator_llm),
    "answer_relevancy": AnswerRelevancy(
        llm=evaluator_llm, embeddings=evaluator_embeddings
    ),
    "context_precision": ContextPrecision(llm=evaluator_llm),
    "context_recall": ContextRecall(llm=evaluator_llm),
    "answer_correctness": AnswerCorrectness(
        llm=evaluator_llm, embeddings=evaluator_embeddings
    ),
}


def to_text(item):
    """Extract text from a context string or document dictionary."""
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("page_content", "text", "content", "chunk"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    value = getattr(item, "page_content", None)
    return value.strip() if isinstance(value, str) else str(item).strip()


def call_rag_api(question):
    start = time.perf_counter()
    response = requests.post(
        RAG_API_URL,
        json={QUESTION_FIELD: question},
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    latency = time.perf_counter() - start

    data = payload.get("data", payload)
    if not isinstance(data, dict):
        raise ValueError("The RAG API must return a JSON object.")

    answer = data.get("answer") or data.get("response") or data.get("result")
    contexts = (
        data.get("retrieved_contexts")
        or data.get("contexts")
        or data.get("context")
        or data.get("source_documents")
    )

    if not answer:
        raise ValueError(f"API response has no answer field. Keys: {list(data)}")
    if isinstance(contexts, str):
        contexts = [contexts]
    if not isinstance(contexts, list) or not contexts:
        raise ValueError(
            "API must return retrieved_contexts (or contexts/source_documents) "
            "as a non-empty list."
        )

    contexts = [to_text(item) for item in contexts]
    contexts = [item for item in contexts if item]
    if not contexts:
        raise ValueError("The API returned no readable retrieved context chunks.")

    return str(answer), contexts, latency


async def evaluate_one(question, reference, answer, contexts):
    """Run the five RAGAS metrics with their required input fields."""
    common = {
        "user_input": question,
        "response": answer,
        "retrieved_contexts": contexts,
        "reference": reference,
    }

    metric_inputs = {
        "faithfulness": {
            "user_input": common["user_input"],
            "response": common["response"],
            "retrieved_contexts": common["retrieved_contexts"],
        },
        "answer_relevancy": {
            "user_input": common["user_input"],
            "response": common["response"],
        },
        "context_precision": {
            "user_input": common["user_input"],
            "reference": common["reference"],
            "retrieved_contexts": common["retrieved_contexts"],
        },
        "context_recall": {
            "user_input": common["user_input"],
            "reference": common["reference"],
            "retrieved_contexts": common["retrieved_contexts"],
        },
        "answer_correctness": {
            "user_input": common["user_input"],
            "response": common["response"],
            "reference": common["reference"],
        },
    }

    scores = {}
    for name, metric in metrics.items():
        try:
            result = await metric.ascore(**metric_inputs[name])
            scores[name] = float(result.value)
            print(f"    {name}: {scores[name]:.4f}")
        except Exception as error:
            scores[name] = None
            print(f"    {name} failed: {error}")
    return scores


async def main():
    rows = []
    print("\nRAG EVALUATION STARTED")
    print(f"API endpoint: {RAG_API_URL}")
    print(f"Evaluator model: {GROQ_MODEL}")
    print(f"Number of test questions: {len(TEST_CASES)}\n")

    try:
        for index, case in enumerate(TEST_CASES, start=1):
            question = case["question"]
            reference = case["reference"]
            print(f"[{index}/{len(TEST_CASES)}] {question}")

            answer, contexts, latency = call_rag_api(question)
            scores = await evaluate_one(question, reference, answer, contexts)

            rows.append({
                "question": question,
                "reference": reference,
                "answer": answer,
                "retrieved_contexts": "\n\n--- CHUNK ---\n\n".join(contexts),
                "retrieved_context_count": len(contexts),
                "api_latency_seconds": round(latency, 3),
                **scores,
            })
            print()
    finally:
        await groq_client.close()

    results = pd.DataFrame(rows)
    output_path = BASE_DIR / "rag_evaluation_results.csv"
    results.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\nAVERAGE RAG EVALUATION SCORES")
    for name in metrics:
        average = pd.to_numeric(results[name], errors="coerce").mean()
        print(f"{name:22s}: {average:.4f}" if pd.notna(average)
              else f"{name:22s}: no successful scores")

    print(f"Average API latency: {results['api_latency_seconds'].mean():.3f} sec")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
