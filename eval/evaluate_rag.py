"""Lightweight RAG evaluation script for measuring retrieval and end-to-end latency.

Usage:
    python3 eval/evaluate_rag.py
"""
import os
import time
import requests

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")
RAG_API_KEY = os.getenv("RAG_API_KEY", "").strip()

SAMPLE_EVAL_CASES = [
    {
        "question": "What is the main topic of this document?",
        "expected_keywords": [],
    },
    {
        "question": "Summarize the key findings or takeaways.",
        "expected_keywords": [],
    },
]


def run_eval() -> None:
    headers = {"X-API-Key": RAG_API_KEY} if RAG_API_KEY else {}

    health = requests.get(f"{API_URL}/health", timeout=5)
    health.raise_for_status()
    docs = requests.get(f"{API_URL}/documents", headers=headers, timeout=5).json().get("documents", [])
    print(f"Connected to {API_URL} | Indexed documents: {len(docs)}")
    if not docs:
        print("Upload at least one document before running end-to-end evaluation.")
        return

    latencies = []
    grounded_count = 0
    for idx, case in enumerate(SAMPLE_EVAL_CASES, start=1):
        start = time.perf_counter()
        resp = requests.post(
            f"{API_URL}/ask",
            headers=headers,
            json={"question": case["question"]},
            timeout=120,
        )
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        if resp.status_code != 200:
            print(f"[{idx}] FAILED ({resp.status_code}): {resp.text}")
            continue

        data = resp.json()
        sources = data.get("sources", [])
        answer = data.get("answer", "")
        if sources:
            grounded_count += 1
        print(
            f"[{idx}] {elapsed:.2f}s | sources={len(sources)} | "
            f"model={data.get('model')} | answer_len={len(answer)}"
        )

    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"\nSummary: {grounded_count}/{len(SAMPLE_EVAL_CASES)} grounded | avg latency: {avg_latency:.2f}s")


if __name__ == "__main__":
    run_eval()
