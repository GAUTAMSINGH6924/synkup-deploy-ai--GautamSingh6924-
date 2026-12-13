
import os
import csv
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "experiments" / "day05_examples.csv"
OUTPUT_FILE = ROOT / "experiments" / "day20_day05_regression_results.csv"

results = []

with open(INPUT_FILE, "r", encoding="utf-8-sig") as file:
    examples = list(csv.DictReader(file))

for example in examples:

    question = example["question"]

    print("\n" + "=" * 60)
    print("Example:", example["example_id"])
    print("Question:", question)

    start_time = time.perf_counter()

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0
        )

        latency = round(time.perf_counter() - start_time, 3)

        answer = response.choices[0].message.content
        usage = response.usage

        result = {
            "example_id": example["example_id"],
            "model": MODEL,
            "question": question,
            "expected_answer": example["expected_answer"],
            "actual_answer": answer,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "latency_seconds": latency,
            "api_status": "success",
            "correctness": "pending",
            "citation": "pending",
            "owner_validation": "pending",
            "notes": ""
        }

        print("\nAI Answer:", answer)
        print("\nExpected Answer:", example["expected_answer"])
        print("Total Tokens:", usage.total_tokens)
        print("Latency:", latency, "seconds")

    except Exception as error:

        result = {
            "example_id": example["example_id"],
            "model": MODEL,
            "question": question,
            "expected_answer": example["expected_answer"],
            "actual_answer": "",
            "prompt_tokens": "",
            "completion_tokens": "",
            "total_tokens": "",
            "latency_seconds": round(
                time.perf_counter() - start_time, 3
            ),
            "api_status": "failed",
            "correctness": "pending",
            "citation": "pending",
            "owner_validation": "pending",
            "notes": str(error)
        }

        print("Error:", error)

    results.append(result)

with open(
    OUTPUT_FILE, "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 60)
print("Day 5 evaluation completed.")
print("Results saved to:", OUTPUT_FILE)