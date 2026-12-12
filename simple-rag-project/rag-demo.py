import os

from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash"

notes = [
    "Ohm's law: current I equals voltage V divided by resistance R.",
    "Ideal voltage sources cannot be connected in parallel unless they have the same voltage.",
    "Ideal current sources can be connected in parallel, and their currents add.",
    "Ideal current sources cannot be connected in series unless they carry the same current.",
    "In a series circuit the same current flows through every resistor.",
    "In a parallel circuit the voltage across every branch is the same.",
]

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
note_vectors = vectorizer.fit_transform(notes)


def retrieve(question, top_k=2, min_score=0.1):
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, note_vectors)[0]
    ranked = sorted(zip(scores, notes), reverse=True)[:top_k]
    return [(score, note) for score, note in ranked if score >= min_score]


def answer(question):
    hits = retrieve(question)
    if not hits:
        return "I don't know. No relevant notes found"

    context = "\n".join(f"- {note}" for _, note in hits)
    prompt = (
        "Answer using ONLY the notes below. "
        "If these notes don't contain the answer, say 'I don't know'.\n\n"
        f"Notes:\n{context}\n\nQuestion: {question}"
    )
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text


if __name__ == "__main__":
    questions = [
        "Can two ideal voltage sources be in parallel?",
        "What happens with ideal current sources in parallel?",
        "Who won the cricket match?",
    ]
    for question in questions:
        print(f"Q: {question}")
        print(f"A: {answer(question)}\n")

    tests = [
        ("What is the relation between current, voltage and resistance?", "Ohm's law"),
        ("Can two ideal voltage sources be in parallel?", "Ideal voltage sources cannot be connected in parallel"),
        ("What happens with ideal current sources in parallel?", "Ideal current sources can be connected in parallel"),
        ("Can ideal current sources be connected in series?", "Ideal current sources cannot be connected in series"),
        ("What is true about current through resistors in series?", "In a series circuit"),
        ("What is true about voltage across branches in parallel?", "In a parallel circuit"),
        ("Why is paralleling batteries with different voltages a problem?", "Ideal voltage sources cannot be connected in parallel"),
    ]
    hits_ok = 0
    for question, expected in tests:
        retrieved_notes = [note for _, note in retrieve(question)]
        if any(expected in note for note in retrieved_notes):
            hits_ok += 1
        else:
            print(f"MISSED: {question}")
    print(f"recall@2: {hits_ok}/{len(tests)}")
