import logging
import time
from typing import Optional

from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_LLM_MODEL
from app.rag.prompt_builder import SYSTEM_INSTRUCTION
from app.review.schemas import ReviewResult

logger = logging.getLogger(__name__)

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

MODELS_TO_TRY = list(dict.fromkeys([GEMINI_LLM_MODEL, "gemini-3.5-flash", "gemini-3.5-flash-lite"]))


def analyze_with_llm(
    prompt: str,
    max_retries: int = 2,
    system_instruction: str = SYSTEM_INSTRUCTION,
) -> Optional[ReviewResult]:
    """Analyzes contract text using Google Gemini with native Pydantic structured output and backoff retries."""
    if not client:
        raise ValueError("GEMINI_API_KEY not found in environment.")

    for model_name in MODELS_TO_TRY:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=ReviewResult,
                        temperature=0.1,
                    ),
                )

                return ReviewResult.model_validate_json(response.text)

            except Exception as e:
                err_str = str(e)
                logger.warning("Model %s attempt %d/%d failed: %s", model_name, attempt + 1, max_retries, err_str)
                if "503" in err_str or "429" in err_str:
                    sleep_sec = 2 ** (attempt + 1)
                    if attempt < max_retries - 1:
                        time.sleep(sleep_sec)

    logger.error("Failed to get a valid response from Gemini after trying all available models.")
    return None
