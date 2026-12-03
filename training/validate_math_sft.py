"""Validate MathMentor math SFT JSONL structure and arithmetic metadata.

This deterministic checker validates declared arithmetic expressions, answer values,
and (where supplied) all accepted roots. It cannot judge teaching quality by itself.
"""
from __future__ import annotations
import argparse, ast, json, math, operator, unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow,
       ast.USub: operator.neg, ast.UAdd: operator.pos}
REQUIRED = ("patient, accurate, and adaptable math tutor",
            "show the relevant rule or formula", "Check arithmetic before answering")

def calc(node):
    if isinstance(node, ast.Expression):
        return calc(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = calc(node.left), calc(node.right)
        if isinstance(node.op, ast.Pow):
            if right == Fraction(1, 2):
                if left < 0:
                    raise ValueError("square root of negative value is unsupported")
                return Fraction(str(math.sqrt(float(left))))
            if right.denominator != 1 or abs(right.numerator) > 8:
                raise ValueError("exponent must be an integer with absolute value <= 8, or 1/2")
            return left ** right.numerator
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("division by zero")
        return OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](calc(node.operand))
    raise ValueError("unsupported expression syntax: " + type(node).__name__)

def evaluate(expression):
    return calc(ast.parse(str(expression), mode="eval"))

def same_number(actual, expected):
    target = Fraction(str(expected))
    return abs(float(actual - target)) <= 1e-8 * max(1.0, abs(float(target)))

def validate(path):
    errors, topics, count, seen_prompts = [], Counter(), 0, set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        count += 1
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("row must be an object")
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise ValueError("need exactly 3 messages")
            if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                raise ValueError("roles must be system,user,assistant")
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                raise ValueError("message content must be non-empty text")
            system, user, assistant = (m["content"] for m in messages)
            normalized_user = " ".join(unicodedata.normalize("NFKC", user).casefold().split())
            if normalized_user in seen_prompts:
                raise ValueError("duplicate normalized user prompt")
            seen_prompts.add(normalized_user)
            if any(term not in system for term in REQUIRED):
                raise ValueError("system prompt is missing a tutoring instruction")
            if "Final answer:" not in assistant:
                raise ValueError("assistant response needs a labeled final answer")
            meta = row.get("metadata")
            if not isinstance(meta, dict) or meta.get("domain") != "math_tutoring":
                raise ValueError("metadata.domain must be math_tutoring")
            for key in ("topic", "level", "common_mistake", "source"):
                if not isinstance(meta.get(key), str) or not meta[key].strip():
                    raise ValueError("metadata." + key + " must be non-empty")
            if meta["level"] not in {"beginner", "intermediate", "advanced"}:
                raise ValueError("invalid difficulty level")
            verification = meta.get("verification")
            if not isinstance(verification, dict):
                raise ValueError("verification metadata is required")
            expressions = verification.get("expressions", verification.get("expression"))
            expected = verification.get("expected")
            if expressions is None or expected is None:
                raise ValueError("verification needs expression(s) and expected value(s)")
            exprs = expressions if isinstance(expressions, list) else [expressions]
            values = expected if isinstance(expected, list) else [expected]
            if len(exprs) != len(values):
                raise ValueError("expression and expected-value counts must match")
            for expression, expected_value in zip(exprs, values):
                actual = evaluate(expression)
                if not same_number(actual, expected_value):
                    raise ValueError(f"{expression} evaluates to {actual}, expected {expected_value}")
            accepted = verification.get("accepted_answers", [])
            if not isinstance(accepted, list):
                raise ValueError("accepted_answers must be a list")
            for answer in accepted:
                if answer not in assistant:
                    raise ValueError(f"accepted solution {answer!r} is missing from assistant response")
            if not accepted:
                expected_values = values
                for value in expected_values:
                    if str(value) not in assistant:
                        raise ValueError(f"expected value {value!r} is missing from assistant response")
            topics[meta["topic"]] += 1
        except Exception as exc:
            errors.append(f"line {line_no}: {exc}")
    if count == 0:
        errors.append("dataset is empty")
    return count, errors, topics, len(seen_prompts)

def main():
    parser = argparse.ArgumentParser(description="Validate MathMentor math-tutoring SFT JSONL")
    parser.add_argument("--input", default="training/data/math_tutoring_sft.jsonl")
    parser.add_argument("--expected-count", type=int, default=55)
    args = parser.parse_args()
    count, errors, topics, unique_prompts = validate(Path(args.input))
    passed = not errors and count == args.expected_count and unique_prompts == count
    print(json.dumps({"examples": count, "unique_prompts": unique_prompts,
                      "topics": dict(sorted(topics.items())), "errors": errors,
                      "status": "PASS" if passed else "FAIL"}, indent=2))
    if not passed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
