import csv
import re
import statistics
from pathlib import Path

from vector_search import VectorSearch
from retrieval_eval import EVIDENCE_RULES, load_examples, normalize_text


ROOT = Path(__file__).resolve().parent.parent


def matches_evidence(result, example):
    rule = EVIDENCE_RULES[example["example_id"]]
    if result["document"] != example["source_document"]:
        return False
    if rule["pages"] is not None and result["page"] not in rule["pages"]:
        return False
    text = normalize_text(result["text"])
    return all(
        re.search(pattern, text) is not None
        for pattern in rule["patterns"]
    )


def evaluate():
    examples = load_examples()
    engine = VectorSearch()
    files = {
        "dense": ROOT / "experiments" / "day20_original7_dense.csv",
        "hybrid": ROOT / "experiments" / "day20_original7_hybrid.csv",
    }

    for mode in ("dense", "hybrid"):
        rows = []
        for example in examples:
            response = engine.search(
                example["question"],
                top_k=len(engine.metadata),
                retrieval_mode=mode
            )
            matches = [
                result
                for result in response["results"]
                if matches_evidence(result, example)
            ]
            rank = matches[0]["rank"] if matches else None
            available = EVIDENCE_RULES[example["example_id"]]["available"]
            rows.append({
                "example_id": example["example_id"],
                "question": example["question"],
                "retrieval_mode": mode,
                "evidence_available": available,
                "evidence_rank": rank or "",
                "evidence_chunk_id": matches[0]["chunk_id"] if matches else "",
                "evidence_page": matches[0]["page"] if matches else "",
                "hit_at_1": int(rank == 1) if rank and available else 0,
                "hit_at_3": int(rank is not None and rank <= 3) if available else 0,
                "hit_at_5": int(rank is not None and rank <= 5) if available else 0,
                "hit_at_10": int(rank is not None and rank <= 10) if available else 0,
                "reciprocal_rank": 1.0 / rank if rank and available else 0.0,
                "retrieval_latency_ms": round(
                    response["retrieval_latency_ms"], 4
                ),
                "status": (
                    "retrieval_success"
                    if rank is not None
                    else "ingestion_blocked" if not available
                    else "retrieval_failure"
                ),
            })

        with open(files[mode], "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        eligible = [row for row in rows if row["evidence_available"]]
        print("=" * 60)
        print(mode.upper(), "ORIGINAL SEVEN")
        print("=" * 60)
        for k in (1, 3, 5, 10):
            hits = sum(row[f"hit_at_{k}"] for row in eligible)
            print(f"Hit@{k}: {hits}/{len(eligible)} ({hits / len(eligible) * 100:.2f}%)")
        print("MRR:", round(statistics.mean(
            row["reciprocal_rank"] for row in eligible
        ), 4))
        print("Mean latency ms:", round(statistics.mean(
            row["retrieval_latency_ms"] for row in rows
        ), 4))
        for example_id in ("EX-01", "EX-06"):
            row = next(row for row in rows if row["example_id"] == example_id)
            print(
                f"{example_id}: rank={row['evidence_rank'] or 'not found'}, "
                f"Hit@3={row['hit_at_3']}, status={row['status']}"
            )
        print("Results:", files[mode])
        print("Groq API calls: 0")


if __name__ == "__main__":
    evaluate()
