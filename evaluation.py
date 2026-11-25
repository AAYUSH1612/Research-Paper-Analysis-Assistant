"""
Short RAG evaluation. Keep next to main.py, then run:  python evaluation_short.py

Retrieval : Hit Rate, Precision, Recall, MRR
Generation: Faithfulness, Answer Relevancy, Context Relevancy, Answer Correctness (1 LLM judge call),
            Token F1, Citation Rate
System    : Latency
"""
import json, re, time
from collections import Counter
from main import GROQ_MODEL, QuestionRequest, ask_question, get_llm

K = 5
TOOTH = "Tooth_Decay_prediction.pdf"
PLANT = "Robust_Medicinal_Plant_Classification_via_Transfer_Learning_and_Compound-Scaled_EfficientNetB0_Architecture.pdf"

# (question, reference answer, PDFs that contain the answer)
TEST_SET = [
    ("What dataset was used in the dental caries paper and how was it split for training and testing?",
     "713 patient radiology images from the Samin Maxillofacial Radiology Center in Tehran were turned into 6032 single tooth images resized to 100x100, split 70% for training (4219) and 30% for testing (1813).",
     [TOOTH]),
    ("Which CNN architectures were compared for diagnosing dental caries and which one performed best?",
     "AlexNet, ResNet50, VGG16 and VGG19 were compared. VGG19 performed best with about 94% accuracy (93.93%), 93% precision, 95% sensitivity and 93% F1-score.",
     [TOOTH]),
    ("Which networks were trained from scratch and which used transfer learning in the dental caries study?",
     "VGG19 and ResNet50 were pre-trained and used transfer learning, while VGG16 and AlexNet were trained from scratch.",
     [TOOTH]),
    ("How did the dental caries models compare with the earlier study by Mao et al.?",
     "The current study had higher accuracy: VGG19 93.93% vs 80.25%, AlexNet 91.17% vs 90.30%, and ResNet-50 92.44% vs 82.72%, using 1517 images compared with 278.",
     [TOOTH]),
    ("What limitations and future work are mentioned in the dental caries paper?",
     "Limitations include limited data, heavy hardware needs, time-consuming labeling of sound and decayed teeth, difficult cropping of single teeth, and private data that prevented direct comparison with other studies. Future work includes a restoration class, caries severity levels, locating caries and a mobile app.",
     [TOOTH]),
    ("What dataset was used in the medicinal plant paper and which plants does it contain?",
     "The Indian Medicinal Leaves Dataset from Kaggle with 1302 images of 12 plants: betel, curry, drumstick, guava, hibiscus, jackfruit, jasmine, lemon, mango, mint, neem and parijatha. Images were resized to 224x224, normalized, and split 80% training and 20% testing.",
     [PLANT]),
    ("Which models were compared for medicinal plant classification and which performed best?",
     "VGG16, VGG19, ResNet, MobileNet and EfficientNet-B0 were compared. EfficientNet-B0 performed best with 99.41% training accuracy, 95.84% validation accuracy, precision 0.9747, recall 0.9735 and F1 score 0.9738.",
     [PLANT]),
    ("How was the EfficientNet-B0 model trained in the medicinal plant paper?",
     "EfficientNet-B0 was pre-trained on ImageNet with frozen base layers and extra dense layers added. It used 224x224 inputs, batch size 32, the Adam optimizer, sparse categorical cross-entropy loss, dropout of 0.5 and early stopping with patience of five epochs.",
     [PLANT]),
    ("How well did VGG16 perform in the medicinal plant classification paper?",
     "VGG16 performed worst with 32.70% training accuracy, 45.29% validation accuracy, precision 0.5123, recall 0.4414 and F1 score 0.4050.",
     [PLANT]),
    ("What future work is suggested in the medicinal plant paper?",
     "Expand the dataset with images from different geographical locations to improve generalizability, and build a unified solution that can detect multiple medicinal leaves under diverse field conditions.",
     [PLANT]),
    ("Compare the best-performing model and its accuracy in the dental caries paper and the medicinal plant paper.",
     "In the dental caries paper VGG19 was best with about 94% accuracy (93.93%). In the medicinal plant paper EfficientNet-B0 was best with 99.41% training accuracy and 95.84% validation accuracy.",
     [TOOTH, PLANT]),
    ("How did VGG16 perform in the dental caries paper compared with the medicinal plant paper?",
     "VGG16 did well on dental caries with 92% accuracy and 97% specificity, but poorly on medicinal plants with 45.29% validation accuracy and an F1 score of 0.4050, showing that performance depends on the dataset and conditions.",
     [TOOTH, PLANT]),
    ("Compare the dataset size, image size and train-test split of the dental caries paper and the medicinal plant paper.",
     "The dental caries paper used 6032 single tooth images at 100x100 with a 70/30 split for two classes (sound and decayed). The medicinal plant paper used 1302 images at 224x224 with an 80/20 split for 12 plant classes.",
     [TOOTH, PLANT]),
]

JUDGE_KEYS = ["faithfulness", "answer_relevancy", "context_relevancy", "answer_correctness"]


def retry(func, *args, **kwargs):
    """Call func; on a Groq 429 rate-limit error wait and try again."""
    for _ in range(5):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if "429" not in str(getattr(e, "detail", e)):
                raise
            time.sleep(15)
    raise RuntimeError("Rate limit kept failing.")


def retrieval_metrics(files, relevant):
    hits = [f in relevant for f in files]  # in rank order
    rank = hits.index(True) + 1 if any(hits) else 0
    return {
        "hit_rate": float(any(hits)),
        "precision": sum(hits) / len(hits) if hits else 0.0,
        "recall": len(set(files) & set(relevant)) / len(relevant),
        "mrr": 1 / rank if rank else 0.0,
    }


def judge(question, answer, context, reference):
    """One LLM call that scores all four generation metrics from 0 to 1."""
    prompt = (
        "Score each item from 0 to 1 and reply with only a JSON object:\n"
        '{"faithfulness": fraction of ANSWER claims supported by CONTEXT,\n'
        ' "answer_relevancy": how well ANSWER addresses QUESTION,\n'
        ' "context_relevancy": fraction of CONTEXT useful for QUESTION,\n'
        ' "answer_correctness": how well ANSWER agrees with REFERENCE in meaning}\n\n'
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nREFERENCE:\n{reference}"
    )
    reply = retry(get_llm().chat.completions.create, model=GROQ_MODEL, temperature=0,
                  messages=[{"role": "user", "content": prompt}])
    try:
        raw = json.loads(re.search(r"\{.*\}", reply.choices[0].message.content, re.S).group())
        return {k: min(float(raw[k]), 1.0) for k in JUDGE_KEYS}
    except Exception:
        return {k: 0.0 for k in JUDGE_KEYS}


def token_f1(answer, reference):
    a, b = re.findall(r"\w+", answer.lower()), re.findall(r"\w+", reference.lower())
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b)) if common else 0.0


def evaluate():
    rows = []
    for question, reference, relevant in TEST_SET:
        start = time.time()
        try:
            out = retry(ask_question, QuestionRequest(question=question, k=K))
        except Exception as e:
            print(f"Skipped '{question}': {getattr(e, 'detail', e)}")
            continue
        latency = time.time() - start

        answer = out["answer"]
        context = "\n\n".join(out["retrieved_context"])
        files = [s["filename"] for s in out["sources"]]
        rows.append({
            "question": question,
            **retrieval_metrics(files, relevant),
            **judge(question, answer, context, reference),
            "token_f1": token_f1(answer, reference),
            "citation_rate": float(bool(re.search(r"\[S\d+\]", answer))),
            "latency_sec": latency,
        })

    if not rows:
        return print("No questions were evaluated.")

    print("\n=== Average scores ===")
    for metric in list(rows[0])[1:]:
        print(f"{metric:<20} {sum(r[metric] for r in rows) / len(rows):.3f}")

    with open("evaluation_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\nPer-question results saved to evaluation_results.json")


if __name__ == "__main__":
    evaluate()