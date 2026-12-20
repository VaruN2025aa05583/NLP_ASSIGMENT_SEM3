"""
Main Pipeline Runner for BITS Pilani AIMLCZG519 Assignment 1 (PS-3)
Group 195: Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs
"""
import argparse
import json
import os
import sys
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_preprocess
from prompts import (
    BATCH_SYSTEM_PROMPT,
    CHALLENGE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_batch_user_prompt,
    build_user_prompt,
)
from llm_analyzer import analyze_batch_llm, call_llm, mock_analyze_review, mock_challenge_review

CHALLENGE_TEXT = (
    "The new design is attractive and navigation is much easier. "
    "Search is still slow, and the app freezes when I upload photos. "
    "I like the new sharing options, but I cannot recommend the app until the crashes are fixed."
)


def rating_to_expected_sentiment(rating):
    """Map star rating to a heuristic expectation (NOT treated as ground truth)."""
    if pd.isna(rating):
        return None
    if rating >= 4:
        return "Positive"
    elif rating <= 2:
        return "Negative"
    return "Neutral"


def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description="ABSA of Mobile App Reviews using LLMs")
    parser.add_argument("--input", default="data/app_reviews.csv", help="Path to input CSV")
    parser.add_argument("--outdir", default="outputs", help="Directory for outputs & plots")
    parser.add_argument("--mode", choices=["llm", "mock"], default="mock", help="Use real LLM API or offline mock")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of reviews processed (0 = all)")
    parser.add_argument("--batch-size", type=int, default=8, help="Reviews per LLM call in llm mode")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("=" * 70)
    print("BITS PILANI - AIMLCZG519 Assignment 1 (PS-3) | GROUP 195")
    print("Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs")
    print("=" * 70)

    # 1. Load & Preprocess
    df, stats = load_and_preprocess(args.input)
    print("\n[1/5] Preprocessing Summary:")
    for k, v in stats.items():
        print(f"   - {k}: {v}")
    df.to_csv(os.path.join(args.outdir, "cleaned_reviews.csv"), index=False)

    # 2. Analyze Reviews
    target_df = df.head(args.limit) if args.limit > 0 else df
    total = len(target_df)
    results = []
    print(f"\n[2/5] Running ABSA on {total} reviews (mode={args.mode}, batch_size={args.batch_size})...")

    if args.mode == "llm":
        rows_list = list(target_df.iterrows())
        for start_idx in range(0, total, args.batch_size):
            chunk = rows_list[start_idx : start_idx + args.batch_size]
            items = [(str(r["review_id"]), str(r["clean_text"])) for _, r in chunk]
            batch_parsed = analyze_batch_llm(
                items=items,
                batch_system_prompt=BATCH_SYSTEM_PROMPT,
                batch_prompt_builder=build_batch_user_prompt,
                single_system_prompt=SYSTEM_PROMPT,
                single_prompt_builder=build_user_prompt,
            )
            for (_, row), parsed in zip(chunk, batch_parsed):
                parsed["rating"] = None if pd.isna(row["rating"]) else int(row["rating"])
                parsed["review_text"] = row["review_text"]
                results.append(parsed)
            done = len(results)
            elapsed = time.time() - start_time
            print(f"   [{done}/{total}] Processed in {elapsed:.1f}s")
    else:
        for idx, (_, row) in enumerate(target_df.iterrows(), start=1):
            rid = str(row["review_id"])
            txt = str(row["clean_text"])
            parsed = mock_analyze_review(rid, txt)
            parsed["rating"] = None if pd.isna(row["rating"]) else int(row["rating"])
            parsed["review_text"] = row["review_text"]
            results.append(parsed)
            if idx % 25 == 0 or idx == total:
                elapsed = time.time() - start_time
                print(f"   [{idx}/{total}] Processed in {elapsed:.1f}s")

    with open(os.path.join(args.outdir, "absa_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n--- Sample Output (First 5 Reviews) ---")
    for sample in results[:5]:
        print(json.dumps(sample, indent=2))

    # 3. Challenge Task
    print("\n[3/5] Running Challenge Task Review...")
    if args.mode == "llm":
        challenge_res, _ = call_llm(
            CHALLENGE_SYSTEM_PROMPT,
            build_user_prompt("CHALLENGE_001", CHALLENGE_TEXT),
        )
    else:
        challenge_res = mock_challenge_review()
    with open(os.path.join(args.outdir, "challenge_result.json"), "w", encoding="utf-8") as f:
        json.dump(challenge_res, f, indent=2)
    print(json.dumps(challenge_res, indent=2))

    # 4. Rating vs Sentiment Comparison & Aspect Aggregation
    print("\n[4/5] Computing Rating-Sentiment Mismatches & Insights...")
    overall_rows = []
    aspect_rows = []
    mismatches = []
    for r in results:
        expected = rating_to_expected_sentiment(r["rating"])
        is_mismatch = (
            expected is not None
            and expected != "Neutral"
            and r["overall_sentiment"] != "Neutral"
            and expected != r["overall_sentiment"]
        )
        if is_mismatch:
            mismatches.append({
                "review_id": r["review_id"],
                "rating": r["rating"],
                "expected_from_rating": expected,
                "text_sentiment": r["overall_sentiment"],
                "review_text": r["review_text"],
            })
        overall_rows.append({
            "review_id": r["review_id"],
            "rating": r["rating"],
            "overall_sentiment": r["overall_sentiment"],
            "is_mismatch": is_mismatch,
        })
        for asp in r.get("aspects", []):
            aspect_rows.append({
                "review_id": r["review_id"],
                "aspect_name": asp.get("aspect_name", "Other"),
                "sentiment": asp.get("sentiment", "Neutral"),
            })

    overall_df = pd.DataFrame(overall_rows)
    aspect_df = pd.DataFrame(aspect_rows)
    mismatch_df = pd.DataFrame(mismatches)
    mismatch_df.to_csv(os.path.join(args.outdir, "rating_sentiment_mismatches.csv"), index=False)

    print(f"   - Total reviews analyzed: {len(overall_df)}")
    print(f"   - Total aspect mentions extracted: {len(aspect_df)}")
    print(f"   - Potential rating-sentiment mismatches flagged: {len(mismatch_df)}")
    if len(mismatch_df) > 0:
        print(mismatch_df[["review_id", "rating", "text_sentiment", "review_text"]].head(5).to_string(index=False))

    # 5. Visualizations
    print("\n[5/5] Generating Visualizations...")
    order = ["Positive", "Neutral", "Negative"]
    palette = {"Positive": "#2E7D32", "Neutral": "#F9A825", "Negative": "#C62828"}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = overall_df["overall_sentiment"].value_counts().reindex(order, fill_value=0)
    bars = ax.bar(counts.index, counts.values, color=[palette[s] for s in order])
    ax.set_title("Overall Sentiment Distribution (Mobile App Reviews)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{int(h)}", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "overall_sentiment_distribution.png"), dpi=150)
    plt.close()

    ct = pd.crosstab(aspect_df["aspect_name"], aspect_df["sentiment"]).reindex(columns=order, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=True).index]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ct.plot(kind="barh", stacked=True, color=[palette[s] for s in order], ax=ax)
    ax.set_title("Aspect-Level Sentiment Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Mentions")
    ax.set_ylabel("Aspect")
    ax.legend(title="Sentiment", loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "aspect_sentiment_distribution.png"), dpi=150)
    plt.close()

    rated_df = overall_df.dropna(subset=["rating"]).copy()
    if len(rated_df) > 0:
        rated_df["rating"] = rated_df["rating"].astype(int)
        rct = pd.crosstab(rated_df["rating"], rated_df["overall_sentiment"]).reindex(columns=order, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        rct.plot(kind="bar", stacked=True, color=[palette[s] for s in order], ax=ax)
        ax.set_title("Star Rating vs. Text-Derived Sentiment", fontsize=13, fontweight="bold")
        ax.set_xlabel("Star Rating")
        ax.set_ylabel("Number of Reviews")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Text Sentiment")
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "rating_vs_sentiment.png"), dpi=150)
        plt.close()

    aspect_summary = ct.sort_values(by="Negative", ascending=False).to_markdown()
    report_md = f"""# Consolidated ABSA Report — Group 195
**Course:** M.Tech. in AIML — NLP Applications (S1-26_AIMLCZG519)  
**Assignment:** Assignment 1 (PS-3) — Aspect-Based Sentiment Analysis of Mobile App Reviews Using LLMs

## Team Members (Group 195)
| S.No | Name | BITS ID |
|------|------|---------|
| 1 | VARUN KUMAR VERMA | 2025aa05583 |
| 2 | VENKATA SURYA HANUMA P | 2024ad05303 |
| 3 | VAMAN GAONKAR | 2025aa05907 |
| 4 | VANGAPANDU CHARAN KUMAR | 2025aa05186 |

## Preprocessing Summary
- Raw reviews: {stats['raw_count']}
- Missing/empty review texts dropped: {stats['missing_text_dropped']}
- Duplicates dropped: {stats['duplicates_dropped']}
- Reviews with missing star ratings (retained for text analysis): {stats['missing_ratings']}
- Clean reviews analyzed: {stats['clean_count']}

## Overall Sentiment Breakdown
{overall_df['overall_sentiment'].value_counts().reindex(order, fill_value=0).to_markdown()}

## Aspect-Level Sentiment Matrix
{aspect_summary}

## Rating–Sentiment Mismatches Flagged
- Total mismatches flagged: **{len(mismatch_df)}** (star ratings are NOT treated as ground truth; mismatches highlight sarcasm, polite high ratings containing complaints, or accidental rating clicks).

## Prioritized Recommendations
1. **P0 — Fix Reliability Defects (Crashes & Photo Upload Freezes):** Address crashes on launch and photo-upload freezes immediately; these block core usage and drive explicit non-recommendations.
2. **P1 — Optimize Search & General Performance:** Reduce search latency, background sync time, and battery drain.
3. **P2 — Improve Usability & Navigation:** Simplify buried settings menus and add adjustable font size options.
4. **P3 — Address Privacy Concerns & Customer Support SLAs:** Clarify permission prompts, simplify account deletion, and shorten billing-support response times.
5. **P4 — Roadmap Feature Requests:** Prioritize offline mode, biometric login, and home-screen widgets after stability is restored.

## Limitations & Error Analysis
- **Mixed Opinions:** Reviews praising UI while condemning crashes require severity-weighted overall sentiment rather than naive majority voting.
- **Sarcasm / Rating Mismatches:** Sarcastic 5-star reviews can fool purely lexical rules; LLMs with explicit prompt rules handle them better.
- **Implicit Aspects:** Complaints without explicit feature keywords may fall under `Other` unless prompted with domain examples.
"""
    with open(os.path.join(args.outdir, "consolidated_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    total_elapsed = time.time() - start_time
    print(f"\nDone in {total_elapsed:.1f}s! All outputs and charts saved to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
