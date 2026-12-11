import numpy as np
from pydantic import BaseModel, ConfigDict
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from llm_router import call_text_llm, call_structured_llm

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

# 1. Lexical TF-IDF Index
VECTORIZER = TfidfVectorizer(stop_words="english")
SOP_TFIDF_VECTORS = VECTORIZER.fit_transform(SOP_CHUNKS)

# 2. Dense Semantic Embedding Index (runs locally on 16GB RAM)
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
SOP_DENSE_VECTORS = EMBEDDER.encode(SOP_CHUNKS, normalize_embeddings=True)


class AuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_grounded: bool
    audited_plan: str
    audit_note: str


def retrieve_and_generate_plan(query: str, category: str, incident_summary: str, severity: str = "Medium") -> dict:
    matched_chunks = []
    scores = []

    # Step A: Exact Category Match (guarantees primary hazard SOP)
    prefix = CATEGORY_TO_SOP_PREFIX.get(category)
    if prefix:
        for chunk in SOP_CHUNKS:
            if chunk.startswith(prefix):
                matched_chunks.append(chunk)
                scores.append(1.0)
                break

    # Step B: Hybrid Dense Semantic (65%) + TF-IDF Lexical (35%) Retrieval
    tfidf_scores = cosine_similarity(VECTORIZER.transform([query]), SOP_TFIDF_VECTORS).flatten()
    query_dense = EMBEDDER.encode([query], normalize_embeddings=True)
    dense_scores = np.dot(SOP_DENSE_VECTORS, query_dense.T).flatten()

    hybrid_scores = (0.65 * dense_scores) + (0.35 * tfidf_scores)
    top_indices = hybrid_scores.argsort()[::-1][:2]

    for idx in top_indices:
        score = float(hybrid_scores[idx])
        chunk = SOP_CHUNKS[idx]
        if score >= 0.25 and chunk not in matched_chunks:
            matched_chunks.append(chunk)
            scores.append(round(score, 3))

    if not matched_chunks:
        matched_chunks = ["General Dispatch Protocol: Verify location and alert nearest PCR/112 unit."]
        scores = [0.0]

    context_text = "\n\n".join(matched_chunks)

    # Step C: Dispatcher Agent Drafts Plan (routed by severity)
    draft_plan, plan_model = call_text_llm(
        system_prompt=(
            "You are an emergency dispatch coordinator. Create a concise 3-bullet immediate action plan "
            "for the incident using ONLY facts, agencies, and phone numbers from the provided SOP Context. "
            "Combine actions if multiple SOPs are provided. Do not invent outside instructions."
        ),
        user_prompt=f"Incident: {incident_summary}\n\nSOP Context:\n{context_text}",
        severity=severity,
    )

    # Step D: Safety Auditor LLM Verifies Grounding
    audit_data, _ = call_structured_llm(
        system_prompt=(
            "You are a strict emergency safety auditor. Verify that every agency, phone number, and instruction "
            "in the Draft Plan is supported by the SOP Context. If anything is hallucinated or missing critical safety "
            "warnings from the SOP, rewrite audited_plan to fix it and set is_grounded to false; otherwise keep it and set true."
        ),
        user_prompt=f"SOP Context:\n{context_text}\n\nDraft Plan:\n{draft_plan}",
        schema_model=AuditResult,
    )

    return {
        "matched_sops": matched_chunks,
        "similarity_scores": scores,
        "action_plan": audit_data["audited_plan"].strip(),
        "model_used": plan_model,
        "audit_status": f"{'VERIFIED' if audit_data['is_grounded'] else 'CORRECTED'}: {audit_data['audit_note']}",
    }