"""Import the approved Foundations of ML Mathematics notes into local MathMentor memory.

Run from the self_learning folder after starting the API:
    python seed_foundations.py
"""
from pathlib import Path
from urllib.request import Request, urlopen
import json

API = "http://127.0.0.1:8787/memory"
SOURCE = Path(__file__).parent / "knowledge" / "foundations_of_ml_mathematics.md"
QUESTION = "What does the approved Foundations of Machine Learning Mathematics reference say?"

def main():
    content = SOURCE.read_text(encoding="utf-8")
    payload = json.dumps({
        "question": QUESTION,
        "content": content
    }).encode("utf-8")
    request = Request(API, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise SystemExit(
            "Could not import notes. Start the MathMentor API on 127.0.0.1:8787, "
            "then run this script again. Details: " + str(exc)
        )
    print("Approved knowledge imported:", result)

if __name__ == "__main__":
    main()
