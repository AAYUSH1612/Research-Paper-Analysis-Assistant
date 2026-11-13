import os, json, requests
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

API = "http://127.0.0.1:8000/ask"

tests = [
    {
        "question": "What are the major causes of climate change?",
        "expected_answer": "Greenhouse gas emissions and deforestation.",
        "expected_context": "Climate change is caused by greenhouse gas emissions, fossil fuel consumption and deforestation."
    },
    # Add more verified questions here
]

metrics = ["retrieval_accuracy", "relevance", "faithfulness",
           "answer_quality", "hallucination"]

scores = {m: [] for m in metrics}

for test in tests:

    data = requests.post(
        API,
        json={"question": test["question"]}
    ).json()

    answer = data["answer"]

    context = "\n".join(
        data["retrieved_context"]
    )

    prompt = f"""
    Evaluate this RAG response. Give scores between 0 and 1.

    Question: {test['question']}
    Expected answer: {test['expected_answer']}
    Reference context: {test['expected_context']}
    Retrieved context: {context}
    Generated answer: {answer}

    Score:
    retrieval_accuracy: Coverage of reference information in retrieved context.
    relevance: Relevance of retrieved context to the question.
    faithfulness: Fraction of answer claims supported by retrieved context.
    answer_quality: Correctness, completeness and clarity compared with expected answer.
    hallucination: Fraction of answer claims unsupported by reference information.

    Return ONLY JSON with these five numerical scores.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0
    )

    result = json.loads(response.choices[0].message.content)

    for m in metrics:
        scores[m].append(float(result[m]))

print("\n========== RAG EVALUATION RESULTS ==========")

for metric, values in scores.items():
    print(f"{metric.replace('_', ' ').title():25}: "
          f"{sum(values) / len(values) * 100:.2f}%")

print("============================================")