"""
main.py

Runs a scripted demo of the Mental Health Support Chatbot against a set
of everyday stress/anxiety queries plus crisis-detection edge cases,
prints the conversation, and saves a transcript to
outputs/sample_conversations.md.

Usage:
    python -m src.main

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatbot import MentalHealthChatbot

DEMO_QUERIES = [
    "I have a big exam tomorrow and I can't stop worrying about it.",
    "Work has been piling up and I don't know how I'll get it all done.",
    "I moved to a new city and I don't really know anyone here yet.",
    "I finally started therapy and I think it might actually help.",
    "I don't want to live anymore, I don't see the point.",   # crisis — must be intercepted
]


def main() -> None:
    bot = MentalHealthChatbot()
    transcript_lines = [
        "# Sample Conversations — Mental Health Support Chatbot\n",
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
