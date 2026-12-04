"""Structural validator for MathMentor broad SFT pack. Not a factuality certificate."""
import argparse,json,re,unicodedata
from collections import Counter
from pathlib import Path
EXPECTED={"mathematics":500,"science_technology":400,"history_geography":300,"computer_science":300,"language_literature":300,"writing_creativity":250,"everyday_practical":250,"education_learning":200,"critical_thinking":150,"arts_culture":150,"business_economics":100,"health_wellbeing_education":100}
def norm(s):
 return " ".join(re.sub(r"[^\w\s]"," ",unicodedata.normalize("NFKC",s).casefold()).split())
def load(paths,seen):
 out=[]
 for p in paths:
  with p.open(encoding="utf-8") as f:
   for n,line in enumerate(f,1):
    if not line.strip():continue
    try:
     r=json.loads(line);m=r["messages"];meta=r["metadata"]
     if not isinstance(m,list) or len(m) not in (3,5):raise ValueError("expected 3 or 5 messages")
     expected=["system","user","assistant"] if len(m)==3 else ["system","user","assistant","user","assistant"]
     if [x.get("role") for x in m]!=expected:raise ValueError("invalid role sequence")
     if any(not isinstance(x.get("content"),str) or not x["content"].strip() for x in m):raise ValueError("empty message")
     for x in m:
      if x["role"]=="user":
       k=norm(x["content"])
       if k in seen:raise ValueError("duplicate normalized prompt")
       seen.add(k)
     minimum_words = 3 if meta.get("domain") == "general_conversation" else 12
     if len(m[-1]["content"].split()) < minimum_words: raise ValueError(f"answer too short (minimum {minimum_words} words)")
     if meta.get("source")!="original_synthetic_mathmentor" or meta.get("review_status")!="automated_checks_only":raise ValueError("source/review metadata mismatch")
     out.append(r)
    except Exception as e:raise SystemExit(f"{p}:{n}: {e}") from e
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument("--conversation",nargs="+",required=True);p.add_argument("--subject",nargs="+",required=True);a=p.parse_args();seen=set()
 c=load([Path(x) for x in a.conversation],seen);s=load([Path(x) for x in a.subject],seen)
 if len(c)!=1000 or len(s)!=3000:raise SystemExit(f"bad counts conversation={len(c)} subject={len(s)}")
 if any(len(r["messages"])!=5 or r["metadata"].get("domain")!="general_conversation" for r in c):raise SystemExit("conversation shape/domain error")
 if any(len(r["messages"])!=3 or r["metadata"].get("domain") not in EXPECTED for r in s):raise SystemExit("subject shape/domain error")
 counts=Counter(r["metadata"]["domain"] for r in s)
 if dict(counts)!=EXPECTED:raise SystemExit(f"domain balance error: {dict(counts)}")
 if len({r["metadata"].get("topic") for r in s})!=120:raise SystemExit("expected 120 topic labels")
 print(json.dumps({"status":"PASS","conversation_examples":len(c),"subject_examples":len(s),"total":4000,"topic_labels":120,"domains":dict(sorted(counts.items())),"unique_user_turns":len(seen),"note":"Structural checks only; factual review, semantic quality review, and held-out model evaluation remain necessary."},indent=2))
if __name__=="__main__":main()
