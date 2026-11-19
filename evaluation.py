"""
RAG evaluation for the Research Paper Analysis Assistant.

Metrics
  Retrieval  : Hit Rate@k, Precision@k, Recall@k, MRR
  Generation : Faithfulness, Answer Relevancy, Context Relevancy,
               Answer Correctness (LLM judge), Token F1, Citation Rate
  System     : Latency (seconds)

Usage: keep this file next to main.py, edit TEST_SET, then run:
    python evaluation.py
"""
import json
import re
import time
from collections import Counter

from main import GROQ_MODEL, QuestionRequest, ask_question, get_llm

K = 5  # number of chunks retrieved per question

# Must match the filenames you upload (the RAG stores the uploaded filename).
TOOTH = "Tooth_Decay_prediction.pdf"
PLANT = "Robust_Medicinal_Plant_Classification_via_Transfer_Learning_and_Compound-Scaled_EfficientNetB0_Architecture.pdf"

# relevant_files = PDFs that actually contain the answer
TEST_SET = [
    # ---------- Dental caries paper ----------
    {
        "question": "What dataset was used in the dental caries paper and how was it split for training and testing?",
        "reference_answer": "713 patient radiology images from the Samin Maxillofacial Radiology Center in Tehran were turned into 6032 single tooth images resized to 100x100, split 70% for training (4219) and 30% for testing (1813).",
        "relevant_files": [TOOTH],
    },
    {
        "question": "Which CNN architectures were compared for diagnosing dental caries and which one performed best?",
        "reference_answer": "AlexNet, ResNet50, VGG16 and VGG19 were compared. VGG19 performed best with about 94% accuracy (93.93%), 93% precision, 95% sensitivity and 93% F1-score.",
        "relevant_files": [TOOTH],
    },
    {
        "question": "Which networks were trained from scratch and which used transfer learning in the dental caries study?",
        "reference_answer": "VGG19 and ResNet50 were pre-trained and used transfer learning, while VGG16 and AlexNet were trained from scratch.",
        "relevant_files": [TOOTH],
    },
    {
        "question": "How did the dental caries models compare with the earlier study by Mao et al.?",
        "reference_answer": "The current study had higher accuracy: VGG19 93.93% vs 80.25%, AlexNet 91.17% vs 90.30%, and ResNet-50 92.44% vs 82.72%, using 1517 images compared with 278.",
        "relevant_files": [TOOTH],
    },
    {
        "question": "What limitations and future work are mentioned in the dental caries paper?",
        "reference_answer": "Limitations include limited data, heavy hardware needs, time-consuming labeling of sound and decayed teeth, difficult cropping of single teeth, and private data that prevented direct comparison with other studies. Future work includes a restoration class, caries severity levels, locating caries and a mobile app.",
        "relevant_files": [TOOTH],
    },

    # ---------- Medicinal plant paper ----------
    {
        "question": "What dataset was used in the medicinal plant paper and which plants does it contain?",
        "reference_answer": "The Indian Medicinal Leaves Dataset from Kaggle with 1302 images of 12 plants: betel, curry, drumstick, guava, hibiscus, jackfruit, jasmine, lemon, mango, mint, neem and parijatha. Images were resized to 224x224, normalized, and split 80% training and 20% testing.",
        "relevant_files": [PLANT],
    },
    {
        "question": "Which models were compared for medicinal plant classification and which performed best?",
        "reference_answer": "VGG16, VGG19, ResNet, MobileNet and EfficientNet-B0 were compared. EfficientNet-B0 performed best with 99.41% training accuracy, 95.84% validation accuracy, precision 0.9747, recall 0.9735 and F1 score 0.9738.",
        "relevant_files": [PLANT],
    },
    {
        "question": "How was the EfficientNet-B0 model trained in the medicinal plant paper?",
        "reference_answer": "EfficientNet-B0 was pre-trained on ImageNet with frozen base layers and extra dense layers added. It used 224x224 inputs, batch size 32, the Adam optimizer, sparse categorical cross-entropy loss, dropout of 0.5 and early stopping with patience of five epochs.",
        "relevant_files": [PLANT],
    },
    {
        "question": "How well did VGG16 perform in the medicinal plant classification paper?",
        "reference_answer": "VGG16 performed worst with 32.70% training accuracy, 45.29% validation accuracy, precision 0.5123, recall 0.4414 and F1 score 0.4050.",
        "relevant_files": [PLANT],
    },
    {
        "question": "What future work is suggested in the medicinal plant paper?",
        "reference_answer": "Expand the dataset with images from different geographical locations to improve generalizability, and build a unified solution that can detect multiple medicinal leaves under diverse field conditions.",
        "relevant_files": [PLANT],
    },

    # ---------- Cross-paper questions (need both PDFs) ----------
    {
        "question": "Compare the best-performing model and its accuracy in the dental caries paper and the medicinal plant paper.",
        "reference_answer": "In the dental caries paper VGG19 was best with about 94% accuracy (93.93%). In the medicinal plant paper EfficientNet-B0 was best with 99.41% training accuracy and 95.84% validation accuracy.",
        "relevant_files": [TOOTH, PLANT],
    },
    {
        "question": "How did VGG16 perform in the dental caries paper compared with the medicinal plant paper?",
        "reference_answer": "VGG16 did well on dental caries with 92% accuracy and 97% specificity, but poorly on medicinal plants with 45.29% validation accuracy and an F1 score of 0.4050, showing that performance depends on the dataset and conditions.",
        "relevant_files": [TOOTH, PLANT],
    },
    {
        "question": "Compare the dataset size, image size and train-test split of the dental caries paper and the medicinal plant paper.",
        "reference_answer": "The dental caries paper used 6032 single tooth images at 100x100 with a 70/30 split for two classes (sound and decayed). The medicinal plant paper used 1302 images at 224x224 with an 80/20 split for 12 plant classes.",
        "relevant_files": [TOOTH, PLANT],
    },
]


# ---------- Retrieval metrics ----------

def retrieval_metrics(retrieved_files, relevant_files):
    relevant = set(relevant_files)
    hits = [f in relevant for f in retrieved_files]  # in rank order
    first_rank = hits.index(True) + 1 if True in hits else None

    return {
        "hit_rate": float(any(hits)),
        "precision": sum(hits) / len(hits) if hits else 0.0,
        "recall": len(relevant & set(retrieved_files)) / len(relevant) if relevant else 0.0,
        "mrr": 1 / first_rank if first_rank else 0.0,
    }


# ---------- Rate-limit handling ----------

def with_retry(func, *args, **kwargs):
    """Call func; if Groq returns a 429 rate-limit error, wait and retry."""
    for _ in range(8):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            text = str(getattr(exc, "detail", exc))
            if "429" not in text and "rate limit" not in text.lower():
                raise
            wait = re.search(r"try again in ([\d.]+)s", text)
            time.sleep(float(wait.group(1)) + 1 if wait else 15)
    raise RuntimeError("Groq rate limit kept failing after 8 retries.")


# ---------- Generation metrics (LLM as judge) ----------

def llm_score(prompt):
    """Ask the Groq LLM for a score between 0 and 1."""
    response = with_retry(
        get_llm().chat.completions.create,
        model=GROQ_MODEL,
        temperature=0,
        messages=[{
            "role": "user",
            "content": prompt + "\n\nReply with only a number between 0 and 1.",
        }],
    )
    match = re.search(r"\d*\.?\d+", response.choices[0].message.content or "")
    return min(float(match.group()), 1.0) if match else 0.0


def faithfulness(answer, context):
    return llm_score(
        "What fraction of the claims in the ANSWER are supported by the CONTEXT?\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )


def answer_relevancy(question, answer):
    return llm_score(
        "How well does the ANSWER address the QUESTION? "
        "(1 = fully, 0 = not at all)\n\n"
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
    )


def context_relevancy(question, context):
    return llm_score(
        "What fraction of the CONTEXT is useful for answering the QUESTION?\n\n"
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"
    )


def answer_correctness(answer, reference):
    return llm_score(
        "How well does the ANSWER agree with the REFERENCE answer in meaning? "
        "(1 = same facts, 0 = contradicts or misses everything)\n\n"
        f"REFERENCE:\n{reference}\n\nANSWER:\n{answer}"
    )


# ---------- Generation metrics (no LLM needed) ----------

def token_f1(answer, reference):
    pred, ref = re.findall(r"\w+", answer.lower()), re.findall(r"\w+", reference.lower())
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def has_citation(answer):
    return float(bool(re.search(r"\[S\d+\]", answer)))


# ---------- Run evaluation ----------

def evaluate():
    results = []

    for item in TEST_SET:
        question = item["question"]
        start = time.time()

        try:
            out = with_retry(ask_question, QuestionRequest(question=question, k=K))
        except Exception as exc:
            print(f"Skipped '{question}': {getattr(exc, 'detail', exc)}")
            continue

        latency = time.time() - start
        answer = out["answer"]
        context = "\n\n".join(out["retrieved_context"])
        files = [s["filename"] for s in out["sources"]]

        scores = retrieval_metrics(files, item["relevant_files"])
        scores.update({
            "faithfulness": faithfulness(answer, context),
            "answer_relevancy": answer_relevancy(question, answer),
            "context_relevancy": context_relevancy(question, context),
            "answer_correctness": answer_correctness(answer, item["reference_answer"]),
            "token_f1": token_f1(answer, item["reference_answer"]),
            "citation_rate": has_citation(answer),
            "latency_sec": latency,
        })
        results.append({"question": question, **scores})

    if not results:
        print("No questions were evaluated.")
        return

    print("\n=== Average scores ===")
    for metric in results[0]:
        if metric != "question":
            average = sum(r[metric] for r in results) / len(results)
            print(f"{metric:<20} {average:.3f}")

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nPer-question results saved to evaluation_results.json")


if __name__ == "__main__":
    evaluate()