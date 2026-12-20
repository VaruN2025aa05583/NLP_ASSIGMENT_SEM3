# BITS Pilani AIMLCZG519 — Assignment 1 (PS-3)
## Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs

### Group 195 Members
| S.No | Name | BITS ID |
|------|------|---------|
| 1 | VARUN KUMAR VERMA | 2025aa05583 |
| 2 | VENKATA SURYA HANUMA P | 2024ad05303 |
| 3 | VAMAN GAONKAR | 2025aa05907 |
| 4 | VANGAPANDU CHARAN KUMAR | 2025aa05186 |

---

## Folder Structure
```
group195_submission/
├── data/
│   └── app_reviews.csv             # 112 mobile app reviews (with noise & missing ratings for preprocessing)
├── src/
│   ├── preprocess.py               # Data cleaning: missing values, duplicates, URLs, typos
│   ├── prompts.py                  # Structured JSON system/user prompts & Challenge Task prompt
│   ├── llm_analyzer.py             # Real OpenAI-compatible LLM caller + offline mock mode
│   └── main.py                     # End-to-end pipeline, evaluation & chart generator
├── outputs/                        # Generated JSON, CSV, report & PNG charts after execution
├── requirements.txt
└── README.md
```

## 1. Install Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS / Prayogshala Virtual Lab:
source venv/bin/activate

pip install -r requirements.txt
```

## 2. Configure API Keys (Environment Variables — Never Hardcoded)
### Option A: OpenAI API (or Groq / OpenRouter)
```bash
export OPENAI_API_KEY="your-api-key-here"
export LLM_MODEL="gpt-4o-mini"
```
On Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="your-api-key-here"
$env:LLM_MODEL="gpt-4o-mini"
```

### Option B: Local Free LLM via Ollama (No Paid API Key Required)
```bash
ollama pull llama3.1
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3.1"
```

## 3. Execute the Application
### Run with real LLM API (or local Ollama):
```bash
python src/main.py --mode llm
```
*(Tip: To test quickly on 10 reviews first, add `--limit 10`.)*

### Run in offline dry-run mode (for quick verification & testing):
```bash
python src/main.py --mode mock
```

## 4. Outputs Generated (Take Screenshots from Here)
After running `src/main.py`, the `outputs/` folder will contain:
- `cleaned_reviews.csv` — Preprocessed dataset
- `absa_results.json` — Structured JSON per review (`review_id`, `overall_sentiment`, `aspects`, `key_topics`, `confidence`)
- `challenge_result.json` — Structured JSON for the Challenge Task review
- `rating_sentiment_mismatches.csv` — Flagged rating vs. text-sentiment mismatches
- `overall_sentiment_distribution.png` — Bar chart of overall sentiment
- `aspect_sentiment_distribution.png` — Stacked bar chart of aspect-level sentiment
- `rating_vs_sentiment.png` — Stacked bar chart comparing star ratings with text sentiment
- `consolidated_report.md` — Summary report with strengths, weaknesses, mismatches & recommendations

> **Prayogshala Reminder:** As required by the assignment instructions, run the experiment on the **Prayogshala Virtual Lab** and attach a screenshot of the portal displaying your student credentials.
