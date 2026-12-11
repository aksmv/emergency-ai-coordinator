from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from database import init_db, save_report, get_all_reports
from extractor import extract_incident_details
from rag import retrieve_and_generate_plan

app = FastAPI(title="Emergency Response Coordinator")
init_db()


class IncomingReport(BaseModel):
    raw_text: str
    source: str = "citizen"


@app.get("/")
def serve_dashboard():
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    return {
        "status": "online",
        "system": "Emergency AI Coordinator",
        "rag": "Dense MiniLM + TF-IDF Hybrid",
        "llm_routing": "Groq (20B/70B) + Gemini Fallback + Safety Auditor"
    }


@app.post("/report")
def receive_report(report: IncomingReport):
    try:
        extracted_data = extract_incident_details(report.raw_text)
        search_query = f"{extracted_data['category']} {extracted_data['summary']} {report.raw_text}"
        sop_result = retrieve_and_generate_plan(
            search_query,
            extracted_data["category"],
            extracted_data["summary"],
            extracted_data["severity"],
        )
        new_id = save_report(report.raw_text, report.source, extracted_data, sop_result)
        return {
            "saved": True,
            "id": new_id,
            "source": report.source,
            "raw_text": report.raw_text,
            "extracted": extracted_data,
            "protocol": sop_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reports")
def list_reports():
    reports = get_all_reports()
    return {"total": len(reports), "reports": reports}