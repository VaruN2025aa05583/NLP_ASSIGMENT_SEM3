"""
Prompt templates for Aspect-Based Sentiment Analysis (ABSA) using LLMs.
Enforces structured JSON output without forcing unsupported aspect labels.
"""

SYSTEM_PROMPT = """You are an expert NLP engineer performing Aspect-Based Sentiment Analysis (ABSA) on mobile app reviews.
Your task is to analyze a single review and return STRICTLY valid JSON (no markdown fences, no extra prose).

Allowed aspects:
- "User Interface"
- "Performance"
- "Features"
- "Ease of Use"
- "Reliability"
- "Privacy"
- "Customer Support"
- "Other"

Rules:
1. Classify overall_sentiment as exactly one of: "Positive", "Negative", or "Neutral".
2. Identify ONLY aspects explicitly supported by text evidence in the review. Do NOT force an aspect label if there is no evidence.
3. For each identified aspect, assign sentiment ("Positive", "Negative", or "Neutral") and provide the exact supporting quote in "evidence".
4. Include "key_topics" (list of short phrases) and "confidence" (float between 0.0 and 1.0).
5. If opinions are mixed across aspects, determine overall_sentiment based on severity and user recommendation intent (e.g., crashes blocking usage weigh heavily).

Required JSON schema:
{
  "review_id": "string",
  "overall_sentiment": "Positive | Negative | Neutral",
  "aspects": [
    {
      "aspect_name": "string",
      "sentiment": "Positive | Negative | Neutral",
      "evidence": "exact substring or short quote from review"
    }
  ],
  "key_topics": ["topic1", "topic2"],
  "confidence": 0.92
}
"""

BATCH_SYSTEM_PROMPT = """You are an expert NLP engineer performing Aspect-Based Sentiment Analysis (ABSA) on multiple mobile app reviews.
Return STRICTLY valid JSON as a JSON array of objects (no markdown fences, no extra prose).

Allowed aspects:
- "User Interface"
- "Performance"
- "Features"
- "Ease of Use"
- "Reliability"
- "Privacy"
- "Customer Support"
- "Other"

Rules:
1. Return one object per input review in the exact same order.
2. Classify overall_sentiment as exactly one of: "Positive", "Negative", or "Neutral".
3. Identify ONLY aspects explicitly supported by text evidence in each review. Do NOT force an aspect label if there is no evidence.
4. For each identified aspect, assign sentiment ("Positive", "Negative", or "Neutral") and provide the exact supporting quote in "evidence".
5. Include "key_topics" (list of short phrases) and "confidence" (float between 0.0 and 1.0).

Required JSON schema:
[
  {
    "review_id": "string",
    "overall_sentiment": "Positive | Negative | Neutral",
    "aspects": [
      {
        "aspect_name": "string",
        "sentiment": "Positive | Negative | Neutral",
        "evidence": "exact substring or short quote from review"
      }
    ],
    "key_topics": ["topic1", "topic2"],
    "confidence": 0.92
  }
]
"""

def build_user_prompt(review_id: str, review_text: str) -> str:
    return f"""Analyze the following mobile app review and return the JSON object.

review_id: "{review_id}"
review_text: "{review_text}"
"""

def build_batch_user_prompt(items: list[tuple[str, str]]) -> str:
    payload = [{"review_id": rid, "review_text": txt} for rid, txt in items]
    import json
    return f"""Analyze the following mobile app reviews and return a JSON array of objects.

reviews:
{json.dumps(payload, indent=2)}
"""

CHALLENGE_SYSTEM_PROMPT = """You are an expert NLP engineer performing deep Aspect-Based Sentiment Analysis (ABSA) on a challenging mixed-opinion mobile app review.
Return STRICTLY valid JSON matching this schema:
{
  "review_id": "CHALLENGE_001",
  "overall_sentiment": "Positive | Negative | Neutral",
  "overall_sentiment_justification": "Explain how mixed aspect opinions affect the decision",
  "most_critical_issue": "Identify the single most critical issue requiring developer attention and why",
  "aspects": [
    {
      "aspect_name": "string",
      "sentiment": "Positive | Negative | Neutral",
      "evidence": "exact quote from review",
      "confidence": 0.95
    }
  ],
  "key_topics": ["topic1", "topic2"],
  "confidence": 0.91
}
"""
