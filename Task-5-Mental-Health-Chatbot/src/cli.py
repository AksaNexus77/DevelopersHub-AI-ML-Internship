"""
cli.py

Interactive command-line interface for the Mental Health Support Chatbot.

Usage:
    python -m src.cli

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

from src.chatbot import MentalHealthChatbot


def run_cli() -> None:
    print("=" * 70)
    print("Mental Health Support Chatbot (Task 5)")
    print("A supportive listener for everyday stress and anxiety.")
    print("This is NOT a crisis service or a substitute for therapy.")
    print("Type how you're feeling, or 'quit' to exit.")
    print("=" * 70)

    bot = MentalHealthChatbot()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTake care of yourself. Goodbye.")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Take care of yourself. Goodbye.")
            break
        if not user_input:
            continue

        response = bot.ask(user_input)
        print(f"\nAssistant: {response}")


if __name__ == "__main__":
    run_cli()
