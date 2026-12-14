"""
Перевірка чат-бота з терміналу, без фронтенду:

    .venv/bin/python scripts/chat_demo.py 2024 21 "Чому Хемілтон заїхав у бокс на 27-му колі?"
    .venv/bin/python scripts/chat_demo.py 2024 21 "Were there safety cars?" --lang en --session R

Потрібен GEMINI_API_KEY у .env.
"""
import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from app.chat import agent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the race chat bot a question")
    parser.add_argument("year", type=int)
    parser.add_argument("round", type=int)
    parser.add_argument("question")
    parser.add_argument("--session", default="R")
    parser.add_argument("--lang", default="uk", choices=["uk", "en"])
    parser.add_argument("-v", "--verbose", action="store_true", help="show tool calls as they happen")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    for noisy in ("fastf1", "urllib3", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    started = time.time()
    result = agent.answer(args.question, args.year, args.round, args.session, lang=args.lang)
    print(result["answer"])
    print(f"\n-- model: {result['model']} | {time.time() - started:.1f}s | tools: {', '.join(result['tools']) or 'none'}")
    for s in result["sources"]:
        print(f"-- source: {s['title']} <{s['url']}>")


if __name__ == "__main__":
    main()
