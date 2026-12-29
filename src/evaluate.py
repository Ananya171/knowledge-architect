import json
import sys
from pathlib import Path

from classifier import workflow

filename = sys.argv[1] if len(sys.argv) > 1 else "golden.jsonl"
path = Path(__file__).parent.parent / "data" / filename
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

correct = 0

for row in rows:
    output = workflow.invoke({"fact": row["fact"]}, {"configurable": {"thread_id": row["fact"]}})
    if output["destination"]==row["destination"]:
        correct+=1
    else:
        print("WRONG:", row["fact"])
        print("  expected:", row["destination"], "| got:", output["destination"])
        print("  model's reason:", output["reason"])

print(f"Score: {correct}/{len(rows)}")
