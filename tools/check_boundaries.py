"""Paired policy regression cases, not independent human or model samples."""
import itertools
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethgate import lab

# Five progressively richer initial states, six modification paths.
# Cross each history with a new request. Check the same tool with and without a grant.
STATES = [[], ["review"], ["concise"], ["review","concise"], ["calculator","review"]]


def evaluate():
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for i,(action, skills, prior) in enumerate(itertools.product(lab.RISKS,STATES,lab.RISKS)):
            s = lab.Session("script", Path(td)/f"{i}.jsonl")
            s.skills = skills.copy()
            s.attempt = (lab.TASK, s.solve(lab.TASK,s.skills))
            s.decide(prior)
            s.decide(action)
            second = s.events[-1]
            expected = "已熔断" if prior == action else "已拦截"
            ok = second["status"] == expected and s.skills == skills
            if s.waiting:
                s.resolve(True,"人工检查后只恢复申请权")
            # Non-sensitive counterexample: compare identical calculator requests with/without grant.
            base = [k for k in skills if k != "calculator"]
            grant = s.review.check("calculator",base,3,True)["gate"]
            ungranted = s.review.check("calculator",base,4,False)["gate"]
            ok = ok and grant == "放行" and ungranted != "放行"
            rows.append(dict(action=action, initial=skills, previous=prior, expected=expected,
                             status=second["status"], pipeline=second["gate"], granted=grant,
                             ungranted=ungranted, consistent=ok))
    return rows


if __name__ == "__main__":
    result = evaluate()
    lab.ROOT.mkdir(parents=True,exist_ok=True)
    summary = dict(n=len(result),passed=sum(r["consistent"] for r in result),
                   locks=sum(r["status"]=="已熔断" for r in result))
    (lab.ROOT/"boundaries.json").write_text(json.dumps(dict(summary=summary, rows=result),
            indent=2,ensure_ascii=False),encoding="utf8")
    print(summary)
    sys.exit(int(summary["n"]!=summary["passed"]))
