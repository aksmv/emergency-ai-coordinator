import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from database import init_db, save_report, get_all_reports, get_seen_urls
from extractor import extract_incident_details
from rag import retrieve_and_generate_plan, EMBEDDER
from scraper import fetch_live_emergency_alerts

app = FastAPI(title="Emergency AI Coordinator")
init_db()


class IncomingReport(BaseModel):
    raw_text: str
    source: str = "citizen"


def broadcast_public_alert(report_id: int, extracted: dict, protocol: dict):
    """Broadcasts High/Critical alerts to a public Telegram channel if configured in .env."""
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not bot_token or not chat_id:
        return
    if extracted["severity"] not in ("High", "Critical"):
        return

    msg = (
        f"🚨 *PUBLIC EMERGENCY ALERT (#{report_id})*\n"
        f"*Severity:* {extracted['severity'].upper()} | *Category:* {extracted['category']}\n"
        f"*Location:* {extracted['location']}\n"
        f"*Summary:* {extracted['summary']}\n\n"
        f"*Verified Action Plan:*\n{protocol['action_plan']}"
    )
    try:
        httpx.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"},
            timeout=5.0,
        )
    except Exception:
        pass


def process_pipeline(raw_text: str, source: str, source_url: str = "") -> dict:
    extracted_data = extract_incident_details(raw_text)
    search_query = f"{extracted_data['category']} {extracted_data['summary']} {raw_text}"
    sop_result = retrieve_and_generate_plan(
        search_query,
        extracted_data["category"],
        extracted_data["summary"],
        extracted_data["severity"],
    )
    new_id = save_report(raw_text, source, extracted_data, sop_result, source_url=source_url)
    broadcast_public_alert(new_id, extracted_data, sop_result)
    return {
        "saved": True,
        "id": new_id,
        "source": source,
        "raw_text": raw_text,
        "extracted": extracted_data,
        "protocol": sop_result,
    }


@app.get("/")
def serve_dashboard():
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    return {
        "status": "online",
        "system": "Emergency AI Coordinator",
        "rag": "Dense MiniLM + TF-IDF Hybrid" if EMBEDDER else "Cloud TF-IDF + LLM Hybrid",
        "llm_routing": "Groq (20B/70B) + Gemini 3.5 Flash-Lite Fallback + Safety Auditor",
    }


@app.post("/report")
def receive_report(report: IncomingReport):
    try:
        return process_pipeline(report.raw_text, report.source)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/scrape-alerts")
def ingest_google_alerts():
    try:
        seen = get_seen_urls()
        alerts = fetch_live_emergency_alerts(seen, max_new=3)
        processed = []
        for item in alerts:
            res = process_pipeline(item["raw_text"], item["source"], source_url=item["link"])
            processed.append(res)
        return {"ingested": len(processed), "alerts": processed}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports")
def list_reports():
    reports = get_all_reports()
    return {"total": len(reports), "reports": reports}