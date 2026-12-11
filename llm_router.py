import os
from dotenv import load_dotenv
from groq import Groq
from google import genai
from google.genai import types

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
gemini_api_key = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=gemini_api_key) if gemini_api_key else None

GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite"


def _clean_schema_for_gemini(schema: dict) -> dict:
    """Removes 'additionalProperties' recursively so Gemini's schema parser accepts it."""
    cleaned = {k: v for k, v in schema.items() if k != "additionalProperties"}
    if "properties" in cleaned:
        cleaned["properties"] = {
            k: _clean_schema_for_gemini(v) for k, v in cleaned["properties"].items()
        }
    return cleaned


def call_structured_llm(system_prompt: str, user_prompt: str, schema_model) -> tuple[dict, str]:
    """Calls Groq structured JSON first; falls back to Gemini structured JSON on failure."""
    try:
        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": True,
                    "schema": schema_model.model_json_schema(),
                },
            },
            temperature=0.1,
        )
        parsed = schema_model.model_validate_json(response.choices[0].message.content)
        return parsed.model_dump(), "groq/gpt-oss-20b"
    except Exception as groq_err:
        if not gemini_client:
            raise groq_err
        clean_schema = _clean_schema_for_gemini(schema_model.model_json_schema())
        response = gemini_client.models.generate_content(
            model=GEMINI_FALLBACK_MODEL,
            contents=f"{system_prompt}\n\nReport:\n{user_prompt}",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=clean_schema,
                temperature=0.1,
            ),
        )
        parsed = schema_model.model_validate_json(response.text)
        return parsed.model_dump(), f"gemini/{GEMINI_FALLBACK_MODEL} (fallback)"


def call_text_llm(system_prompt: str, user_prompt: str, severity: str = "Medium") -> tuple[str, str]:
    """Routes High/Critical incidents to 70B reasoning model; falls back to Gemini on error."""
    primary_model = "llama-3.3-70b-versatile" if severity in ("High", "Critical") else "openai/gpt-oss-20b"
    try:
        response = groq_client.chat.completions.create(
            model=primary_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content.strip(), f"groq/{primary_model}"
    except Exception as groq_err:
        if not gemini_client:
            raise groq_err
        response = gemini_client.models.generate_content(
            model=GEMINI_FALLBACK_MODEL,
            contents=f"{system_prompt}\n\n{user_prompt}",
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return response.text.strip(), f"gemini/{GEMINI_FALLBACK_MODEL} (fallback)"