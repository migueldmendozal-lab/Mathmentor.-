import argparse,json,unicodedata
from collections import Counter
from pathlib import Path
EXPECTED={"mathematics":500,"science_technology":500,"history_geography":500,"computer_science":500,"language_literature":500,"writing_creativity":500,"everyday_practical":500,"education_learning":500,"critical_thinking":500,"arts_culture":500,"business_economics":500,"health_wellbeing_education":500,"environment_sustainability":500,"civics_law_society":500}
def norm(s):
    return " ".join("".join(ch.casefold() if ch.isalnum() else " " for ch in unicodedata.normalize("NFKC",s)).split())
def load(paths,seen,kind):
    out=[]
    for fn in paths:
        with Path(fn).open(encoding="utf-8") as f:
            for n,line in enumerate(f,1):
                if not line.strip(): continue
                try:
                    r=json.loads(line); m=r["messages"]; meta=r["metadata"]
                    if [x.get("role") for x in m]!=["system","user","assistant"]: raise ValueError("message role/shape")
                    if any(not isinstance(x.get("content"),str) or not x["content"].strip() for x in m): raise ValueError("empty content")
                    k=norm(m[1]["content"])
                    if not k or k in seen: raise ValueError("empty or duplicate normalized prompt")
                    seen.add(k)
                    if len(m[-1]["content"].split()) < (3 if kind=="conversation" else 12): raise ValueError("answer too short")
                    if meta.get("source")!="original_synthetic_mathmentor" or meta.get("review_status")!="automated_checks_only": raise ValueError("metadata")
                    out.append(r)
                except Exception as e: raise SystemExit(f"{fn}:{n}: {e}")
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--conversation",nargs="+",required=True)
    p.add_argument("--subject",nargs="+",required=True)
    a=p.parse_args(); seen=set()
    c=load(a.conversation,seen,"conversation"); s=load(a.subject,seen,"subject")
    if len(c)!=4000 or len(s)!=7000: raise SystemExit(f"counts: conversation={len(c)} subject={len(s)}")
    if any(r["metadata"].get("domain")!="general_conversation" for r in c): raise SystemExit("conversation domain")
    if any(r["metadata"].get("domain") not in EXPECTED for r in s): raise SystemExit("subject domain")
    counts=Counter(r["metadata"]["domain"] for r in s)
    if dict(counts)!=EXPECTED: raise SystemExit(f"domain counts mismatch: {dict(counts)}")
    print(json.dumps({"status":"PASS","new_conversation":len(c),"new_subject":len(s),"new_examples":len(c)+len(s),"unique_primary_user_prompts":len(seen),"domain_counts":dict(counts),"scope":"Structural and exact prompt checks only; not semantic or factual quality certification."},indent=2))
if __name__=="__main__": main()
