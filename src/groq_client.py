
import os
import time

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq


ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")


class GroqClient:

    def __init__(self):

        api_key = os.getenv("GROQ_API_KEY")

        self.model = os.getenv("GROQ_MODEL")

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing")

        if not self.model:
            raise ValueError("GROQ_MODEL is missing")

        self.client = Groq(api_key=api_key)

        print("Groq client initialized")
        print("Model:", self.model)


    def generate(self, messages, temperature=0):

        if not messages:
            raise ValueError("Messages cannot be empty")

        start_time = time.perf_counter()

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        usage = response.usage

        answer = response.choices[0].message.content

        return {
            "answer": answer,
            "model": self.model,
            "prompt_tokens": (
                usage.prompt_tokens if usage else None
            ),
            "completion_tokens": (
                usage.completion_tokens if usage else None
            ),
            "total_tokens": (
                usage.total_tokens if usage else None
            ),
            "latency_ms": latency_ms,
            "finish_reason": (
                response.choices[0].finish_reason
            )
        }


if __name__ == "__main__":

    llm = GroqClient()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "Reply with only: API connection successful"
        }
    ]

    result = llm.generate(messages)

    print("\nAPI Response:", result["answer"])

    print("\nModel:", result["model"])

    print("Prompt tokens:", result["prompt_tokens"])

    print("Completion tokens:", result["completion_tokens"])

    print("Total tokens:", result["total_tokens"])

    print(
        "Latency:",
        round(result["latency_ms"], 4),
        "ms"
    )

    print("Finish reason:", result["finish_reason"])
