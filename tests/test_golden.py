import json
from pathlib import Path

def test_golden_data_is_valid():
    path = Path(__file__).parent.parent / "data" / "golden.json1"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 10
    for row in rows:
        assert row["destination"] in {"ontology", "rag", "prompt"}
        assert row["fact"] and row["reason"]