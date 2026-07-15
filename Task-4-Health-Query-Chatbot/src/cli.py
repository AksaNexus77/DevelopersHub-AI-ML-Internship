"""
cli.py

Interactive command-line interface for the Health Query Chatbot.

Usage:
    python -m src.cli

Author: DevelopersHub AI/ML Engineering Internship - Task 4
"""

from src.chatbot import HealthChatbot


def run_cli() -> None:
    print("=" * 70)
    print("General Health Query Chatbot (Task 4)")
    print("Type your health question, or 'quit' to exit.")
    print("=" * 70)

    bot = HealthChatbot()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! Stay healthy.")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye! Stay healthy.")
            break
        if not user_input:
            continue

        response = bot.ask(user_input)
        print(f"\nAssistant: {response}")


if __name__ == "__main__":
    run_cli()
