import os
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class ExtractedIncident(BaseModel):
    model_config = ConfigDict(extra="forbid")  # Required by Groq strict JSON schema
    
    category: Literal["Fire", "Road Accident", "Flooding", "Medical", "Power/Infrastructure", "Other"]
    location: str = Field(description="Extracted street, landmark, metro station, or 'Unknown' if not mentioned")
    severity: Literal["Low", "Medium", "High", "Critical"]
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    summary: str = Field(description="One-sentence clean summary for emergency dispatchers")

def extract_incident_details(raw_text: str) -> dict:
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "Extract structured emergency incident details from the report. If location is vague or missing, set location to 'Unknown' and lower confidence."
            },
            {
                "role": "user",
                "content": raw_text
            }
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "extracted_incident",
                "strict": True,
                "schema": ExtractedIncident.model_json_schema()
            }
        },
        temperature=0.1,
    )
    
    parsed = ExtractedIncident.model_validate_json(response.choices[0].message.content)
    return parsed.model_dump()