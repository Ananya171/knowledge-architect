import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "src"))   # so Python can find classifier.py

from classifier import validate,route

from langgraph.graph import END

def test_low_confidence_needs_review():
    result = validate({"fact": "A Nurse is an Employee", "confidence": 0.5, "ambiguous": False})
    assert result["needs_review"] is True

def test_rule_word_with_number_needs_review():
    result = validate({"fact": "Students need 75% attendance", "confidence": 0.95, "ambiguous": False})
    assert result["needs_review"] is True

def test_easy_fact_is_not_flagged():
    result = validate({"fact": "A Nurse is a type of Employee", "confidence": 0.95, "ambiguous": False})
    assert result["needs_review"] is False

def test_flagged_fact_goes_to_human_review():
    assert route({"needs_review": True}) == "human_review"

def test_clear_fact_goes_to_end():
    assert route({"needs_review": False}) == END