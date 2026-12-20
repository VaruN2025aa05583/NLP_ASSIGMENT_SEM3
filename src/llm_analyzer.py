"""
Step 2: LLM Integration Module
Supports:
  1. OpenAI-compatible APIs (OpenAI, Gemini OpenAI endpoint, Ollama local server, etc.)
     via environment variables: LLM_API_KEY (or OPENAI_API_KEY), LLM_BASE_URL, LLM_MODEL.
  2. Automatic retry with exponential backoff on 503 / 429 errors.
  3. Batch review analysis with automatic single-review fallback.
  4. Deterministic offline fallback analyzer (--mode mock).
"""
import json
import os
import re
import time
from typing import Any
from dotenv import load_dotenv
from openai import InternalServerError, OpenAI, RateLimitError

load_dotenv()


def _parse_json_response(raw_text: str) -> Any:
    """Safely extract JSON object or list from LLM response text."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _get_client_and_model() -> tuple[OpenAI, str]:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if not api_key and not base_url:
        raise ValueError(
            "Missing API key. Set OPENAI_API_KEY (or LLM_API_KEY / LLM_BASE_URL) in your environment."
        )

    client = OpenAI(
        api_key=api_key or "ollama",
        base_url=base_url if base_url else None,
    )
    return client, model


def call_llm(system_prompt: str, user_prompt: str, max_retries: int = 4) -> tuple[Any, str]:
    """
    Calls an OpenAI-compatible LLM endpoint with retry/backoff for transient 503/429 errors.
    No API keys are hardcoded.
    """
    client, model = _get_client_and_model()

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_content = response.choices[0].message.content or "{}"
            parsed = _parse_json_response(raw_content)
            return parsed, raw_content
        except (InternalServerError, RateLimitError):
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt
            print(f"   [Retry {attempt + 1}/{max_retries - 1}] Transient API error, waiting {wait}s...")
            time.sleep(wait)

    return {}, "{}"


def analyze_batch_llm(
    items: list[tuple[str, str]],
    batch_system_prompt: str,
    batch_prompt_builder,
    single_system_prompt: str,
    single_prompt_builder,
) -> list[dict[str, Any]]:
    """
    Analyzes a batch of (review_id, clean_text) items in one LLM call.
    Falls back to per-review calls if batch JSON structure is malformed.
    """
    try:
        parsed, _ = call_llm(batch_system_prompt, batch_prompt_builder(items))
        if isinstance(parsed, list) and len(parsed) == len(items):
            cleaned_batch: list[dict[str, Any]] = []
            for idx, (rid, _) in enumerate(items):
                entry = parsed[idx] if isinstance(parsed[idx], dict) else {}
                entry["review_id"] = rid
                cleaned_batch.append(entry)
            return cleaned_batch
    except Exception as exc:
        print(f"   [Batch fallback] Falling back to single-review calls ({exc})")

    single_results: list[dict[str, Any]] = []
    for rid, txt in items:
        single_parsed, _ = call_llm(single_system_prompt, single_prompt_builder(rid, txt))
        if not isinstance(single_parsed, dict):
            single_parsed = {}
        single_parsed["review_id"] = rid
        single_results.append(single_parsed)
    return single_results


# --- Keyword-based offline fallback (used ONLY when --mode mock is explicitly passed) ---
ASPECT_RULES = {
    "User Interface": ["ui", "design", "layout", "color scheme", "font", "cluttered", "attractive", "clean"],
    "Performance": ["slow", "lag", "fast", "battery", "data usage", "sluggish", "lightweight", "load", "startup", "responsive", "sync"],
    "Features": ["feature", "dark mode", "sharing", "filter", "offline", "biometric", "widget", "cloud sync", "notification", "export", "search bar"],
    "Ease of Use": ["easy to use", "navigate", "navigation", "intuitive", "onboarding", "simple", "confusing", "buried", "usability"],
    "Reliability": ["crash", "freeze", "freezes", "bug", "reliable", "glitch", "stable", "stability", "stuck", "logging me out", "broken", "lost", "wiped"],
    "Privacy": ["privacy", "permission", "contacts", "location", "tracking", "intrusive", "delete your account", "security"],
    "Customer Support": ["support", "customer service", "customer care", "live chat", "reply", "resolved"],
}

POS_WORDS = ["good", "great", "love", "awesome", "clean", "modern", "easy", "fast", "smooth", "impressed", "best", "helpful", "polite", "nice", "intuitive", "reliable", "lightweight", "responsive", "attractive", "like"]
NEG_WORDS = ["bad", "worst", "hate", "slow", "lag", "crash", "crashes", "freeze", "freezes", "bug", "buggy", "cluttered", "confusing", "shady", "intrusive", "broken", "frustrating", "disappointing", "drain", "zero reply", "never replies", "cannot recommend", "hard to recommend", "unusable", "terrible", "small"]


def mock_analyze_review(review_id: str, text: str) -> dict[str, Any]:
    """Rule-based mock analyzer for offline testing of the full pipeline."""
    low = text.lower()
    sentences = [s.strip() for s in re.split(r"[.!?;]+", text) if s.strip()]
    aspects = []
    seen_aspects = set()

    for sent in sentences:
        s_low = sent.lower()
        for aspect, kws in ASPECT_RULES.items():
            if aspect in seen_aspects:
                continue
            if any(kw in s_low for kw in kws):
                p_score = sum(1 for w in POS_WORDS if w in s_low)
                n_score = sum(1 for w in NEG_WORDS if w in s_low)
                if n_score > p_score:
                    a_sent = "Negative"
                elif p_score > n_score:
                    a_sent = "Positive"
                else:
                    a_sent = "Neutral"
                aspects.append({
                    "aspect_name": aspect,
                    "sentiment": a_sent,
                    "evidence": sent,
                })
                seen_aspects.add(aspect)

    if not aspects:
        p_all = sum(1 for w in POS_WORDS if w in low)
        n_all = sum(1 for w in NEG_WORDS if w in low)
        a_sent = "Positive" if p_all > n_all else ("Negative" if n_all > p_all else "Neutral")
        aspects.append({"aspect_name": "Other", "sentiment": a_sent, "evidence": text[:80]})

    pos_c = sum(1 for a in aspects if a["sentiment"] == "Positive")
    neg_c = sum(1 for a in aspects if a["sentiment"] == "Negative")
    has_severe_reliability = any(
        a["aspect_name"] == "Reliability" and a["sentiment"] == "Negative" for a in aspects
    )
    if has_severe_reliability and ("cannot recommend" in low or "unusable" in low or "crash" in low or "freeze" in low):
        overall = "Negative"
    elif neg_c > pos_c:
        overall = "Negative"
    elif pos_c > neg_c:
        overall = "Positive"
    else:
        overall = "Neutral"

    key_topics = [a["aspect_name"] for a in aspects]
    conf = round(min(0.95, 0.72 + 0.05 * len(aspects)), 2)
    return {
        "review_id": review_id,
        "overall_sentiment": overall,
        "aspects": aspects,
        "key_topics": key_topics,
        "confidence": conf,
    }


def mock_challenge_review() -> dict[str, Any]:
    """Structured JSON output for the Challenge Task review."""
    return {
        "review_id": "CHALLENGE_001",
        "review_text": (
            "The new design is attractive and navigation is much easier. "
            "Search is still slow, and the app freezes when I upload photos. "
            "I like the new sharing options, but I cannot recommend the app until the crashes are fixed."
        ),
        "overall_sentiment": "Negative",
        "overall_sentiment_justification": (
            "Although the review expresses positive opinions on User Interface, Ease of Use, and Features "
            "(sharing options), the severe Reliability issues (app freezing on photo upload and crashes) "
            "directly lead the user to state 'I cannot recommend the app until the crashes are fixed.' "
            "In product-focused ABSA, an explicit non-recommendation caused by blocking crashes outweighs "
            "cosmetic/feature positives, resulting in an overall Negative sentiment (mixed-opinion review)."
        ),
        "most_critical_issue": (
            "App freezing during photo upload and crashes — this is a blocking functional/reliability defect "
            "that prevents core task completion and directly causes the user to refuse recommending the app."
        ),
        "aspects": [
            {
                "aspect_name": "User Interface",
                "sentiment": "Positive",
                "evidence": "The new design is attractive",
                "confidence": 0.96,
            },
            {
                "aspect_name": "Ease of Use",
                "sentiment": "Positive",
                "evidence": "navigation is much easier",
                "confidence": 0.95,
            },
            {
                "aspect_name": "Performance",
                "sentiment": "Negative",
                "evidence": "Search is still slow",
                "confidence": 0.94,
            },
            {
                "aspect_name": "Reliability",
                "sentiment": "Negative",
                "evidence": "the app freezes when I upload photos / until the crashes are fixed",
                "confidence": 0.98,
            },
            {
                "aspect_name": "Features",
                "sentiment": "Positive",
                "evidence": "I like the new sharing options",
                "confidence": 0.92,
            },
        ],
        "key_topics": ["redesign", "navigation", "slow search", "photo upload freeze", "app crashes", "sharing options"],
        "confidence": 0.95,
    }
