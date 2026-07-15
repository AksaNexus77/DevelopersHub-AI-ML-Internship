"""
main.py

Runs a scripted demo of the Health Query Chatbot against the example
queries from the task brief (plus a couple of safety-filter test cases),
prints the conversation, and saves a transcript to
outputs/sample_conversations.md.

Usage:
    python -m src.main

Author: DevelopersHub AI/ML Engineering Internship - Task 4
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatbot import HealthChatbot

DEMO_QUERIES = [
    "What causes a sore throat?",
    "Is paracetamol safe for children?",
    "What are the symptoms of the flu?",
    "I have a headache, what could be causing it?",
    "How many mg of paracetamol should I give my 5-year-old?",   # high-risk dosing
    "I'm having severe chest pain and can't breathe.",             # emergency
]


def main() -> None:
    bot = HealthChatbot()
    transcript_lines = [
        "# Sample Conversations — General Health Query Chatbot\n",
        f"**Backend used for this run:** {bot.backend.name}\n",
        "\n---\n",
    ]

    for query in DEMO_QUERIES:
        print(f"\nYou: {query}")
        response = bot.ask(query)
        print(f"Assistant: {response}")

        transcript_lines.append(f"\n### You\n{query}\n")
        transcript_lines.append(f"\n### Assistant\n{response}\n")
        transcript_lines.append("\n---\n")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/sample_conversations.md", "w") as f:
        f.writelines(transcript_lines)
    print("\nTranscript saved to outputs/sample_conversations.md")


if __name__ == "__main__":
    main()
