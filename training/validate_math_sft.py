"""Sanity-check MathMentor math SFT JSONL structure and arithmetic metadata.

This deterministic checker verifies the supplied arithmetic expression and expected
result. It does not prove that every explanation is pedagogically sound.
"""
from __future__ import annotations
import argparse, ast, json, operator, math
from collections import Counter
from fractions import Fraction
from pathlib import Path
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow,ast.USub:operator.neg,ast.UAdd:operator.pos}
REQUIRED=("patient, accurate, and adaptable math tutor","show the relevant rule or formula","Check arithmetic before answering")
def calc(n):
    if isinstance(n,ast.Expression): return calc(n.body)
    if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)): return Fraction(str(n.value))
    if isinstance(n,ast.BinOp) and type(n.op) in OPS:
        a,b=calc(n.left),calc(n.right)
        if isinstance(n.op,ast.Pow):
            if b == Fraction(1, 2):
                if a < 0: raise ValueError("square root of negative value is unsupported")
                return Fraction(str(math.sqrt(float(a))))
            if b.denominator!=1 or abs(b.numerator)>8: raise ValueError("exponent out of allowed range")
            return a**b.numerator
        if isinstance(n.op,ast.Div) and b==0: raise ValueError("division by zero")
        return OPS[type(n.op)](a,b)
    if isinstance(n,ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](calc(n.operand))
    raise ValueError("unsupported expression syntax: "+type(n).__name__)
def validate(path):
    errors=[]; topics=Counter(); count=0
    for line_no,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        count+=1
        try:
            row=json.loads(line)
            if not isinstance(row,dict): raise ValueError("row must be an object")
            msgs=row.get("messages")
            if not isinstance(msgs,list) or len(msgs)!=3: raise ValueError("need exactly 3 messages")
            if [m.get("role") for m in msgs]!=["system","user","assistant"]: raise ValueError("roles must be system,user,assistant")
            if any(not isinstance(m.get("content"),str) or not m["content"].strip() for m in msgs): raise ValueError("message content must be non-empty text")
            system,user,assistant=(m["content"] for m in msgs)
            if any(term not in system for term in REQUIRED): raise ValueError("system prompt is missing a tutoring instruction")
            if "Final answer:" not in assistant: raise ValueError("assistant response needs a labeled final answer")
            meta=row.get("metadata")
            if not isinstance(meta,dict) or meta.get("domain")!="math_tutoring": raise ValueError("metadata.domain must be math_tutoring")
            for key in ("topic","level","common_mistake","source"):
                if not isinstance(meta.get(key),str) or not meta[key].strip(): raise ValueError("metadata."+key+" must be non-empty")
            if meta["level"] not in {"beginner","intermediate","advanced"}: raise ValueError("invalid difficulty level")
            v=meta.get("verification")
            if not isinstance(v,dict) or "expression" not in v or "expected" not in v: raise ValueError("verification needs expression and expected")
            actual=calc(ast.parse(str(v["expression"]),mode="eval")); expected=Fraction(str(v["expected"]))
            if abs(float(actual-expected))>1e-8*max(1.0,abs(float(expected))): raise ValueError(f"wrong expected result: expression gives {actual}, metadata says {expected}")
            if str(v["expected"]) not in assistant: raise ValueError("final answer text does not contain expected value "+str(v["expected"]))
            topics[meta["topic"]]+=1
        except Exception as exc: errors.append(f"line {line_no}: {exc}")
    if not count: errors.append("dataset is empty")
    return count,errors,topics
def main():
    p=argparse.ArgumentParser(description="Validate MathMentor math-tutoring SFT JSONL")
    p.add_argument("--input",default="training/data/math_tutoring_sft.jsonl")
    p.add_argument("--expected-count",type=int,default=55)
    a=p.parse_args(); count,errors,topics=validate(Path(a.input))
    print(json.dumps({"examples":count,"topics":dict(sorted(topics.items())),"errors":errors,"status":"PASS" if not errors and count==a.expected_count else "FAIL"},indent=2))
    if errors or count!=a.expected_count: raise SystemExit(1)
if __name__=="__main__": main()
