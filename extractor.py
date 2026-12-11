from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from llm_router import call_structured_llm


class ExtractedIncident(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["Fire", "Road Accident", "Flooding", "Medical", "Power/Infrastructure", "Other"]
    location: str = Field(description="Extracted street, landmark, metro station, or 'Unknown' if not mentioned")
    severity: Literal["Low", "Medium", "High", "Critical"]
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    summary: str = Field(description="One-sentence clean summary for emergency dispatchers")


def extract_incident_details(raw_text: str) -> dict:
    system_prompt = (
        "Extract structured emergency incident details from the report. "
        "If location is vague or missing, set location to 'Unknown' and lower confidence."
    )
    data, model_used = call_structured_llm(system_prompt, raw_text, ExtractedIncident)
    data["extraction_model"] = model_used
    return data