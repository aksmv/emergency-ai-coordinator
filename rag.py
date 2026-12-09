import os
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SOP_FILE = "sop_manual.txt"

CATEGORY_TO_SOP_PREFIX = {
    "Fire": "[SOP-01:",
    "Road Accident": "[SOP-02:",
    "Flooding": "[SOP-03:",
    "Medical": "[SOP-04:",
    "Power/Infrastructure": "[SOP-05:",
}

def load_sop_chunks() -> list[str]:
    with open(SOP_FILE, "r", encoding="utf-8") as f:
        text = f.read().strip()
    return [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

SOP_CHUNKS = load_sop_chunks()
VECTORIZER = TfidfVectorizer(stop_words="english")
SOP_VECTORS = VECTORIZER.fit_transform(SOP_CHUNKS)

def retrieve_and_generate_plan(query: str, category: str, incident_summary: str) -> dict:
    matched_chunks = []
    scores = []

    # 1. Exact Category Match (guarantees primary hazard SOP is never missed)
    prefix = CATEGORY_TO_SOP_PREFIX.get(category)
    if prefix:
        for chunk in SOP_CHUNKS:
            if chunk.startswith(prefix):
                matched_chunks.append(chunk)
                scores.append(1.0)
                break

    # 2. Secondary TF-IDF Keyword Retrieval (catches secondary hazards like "pipeline")
    query_vector = VECTORIZER.transform([query])
    similarities = cosine_similarity(query_vector, SOP_VECTORS).flatten()
    top_indices = similarities.argsort()[::-1][:2]

    for idx in top_indices:
        score = float(similarities[idx])
        chunk = SOP_CHUNKS[idx]
        if score >= 0.05 and chunk not in matched_chunks:
            matched_chunks.append(chunk)
            scores.append(round(score, 3))

    if not matched_chunks:
        matched_chunks = ["General Dispatch Protocol: Verify location and alert nearest PCR/112 unit."]
        scores = [0.0]

    context_text = "\n\n".join(matched_chunks)

    # 3. Grounded Generation
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an emergency dispatch coordinator. Create a concise 3-bullet immediate action plan "
                    "for the incident using ONLY facts, agencies, and phone numbers from the provided SOP Context. "
                    "Combine actions if multiple SOPs are provided. Do not invent outside instructions."
                )
            },
            {
                "role": "user",
                "content": f"Incident: {incident_summary}\n\nSOP Context:\n{context_text}"
            }
        ],
        temperature=0.1,
    )

    return {
        "matched_sops": matched_chunks,
        "similarity_scores": scores,
        "action_plan": response.choices[0].message.content.strip()
    }