from typing import Literal,TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
import re
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
import json
from pathlib import Path

load_dotenv()

LOG = Path(__file__).parent.parent / "data" / "review_log.jsonl"

class Decision(BaseModel):
    destination:Literal["ontology", "rag", "prompt"]
    reason:str
    confidence:float = Field(ge=0, le=1)
    ambiguous: bool = Field(description="True if the fact could reasonably belong to more than one destination")

class state(TypedDict):

    fact:str
    destination:str
    reason:str
    confidence:float
    needs_review:bool
    ambiguous: bool = Field(description="True if the fact could reasonably belong to more than one destination")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(Decision)

RULES = """Decide where a fact belongs.
ontology: stable types of things and how they connect.
rag: detailed or changing information that is looked up when needed, including organisation policies, limits, fees and eligibility criteria.
prompt: an instruction about how the agent itself must behave.
A rule that applies to people (students, staff, customers) is not a prompt rule."""

def classify(state:state):
    res = llm.invoke([("system",RULES),("human",state["fact"])])
    return res.model_dump()

def find_previous(fact):
    if not LOG.exists():                 # nothing has been reviewed yet
        return None

    previous = None
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():             # skip blank lines
            continue
        entry = json.loads(line)         # text back into a dictionary
        if entry["fact"].strip().lower() == fact.strip().lower():
            previous = entry["chosen"]   # later entries replace earlier ones
    return previous

def validate(state:state):
    fact = state["fact"].lower()
    has_rule_word = re.search(r"\b(must|need|never|always)\b", fact)
    has_number = re.search(r"\d", fact)
    mixed = bool(has_rule_word and has_number)
    previous = find_previous(state["fact"])
    conflict = previous is not None and previous != state.get("destination")
    return {"needs_review": state["confidence"] < 0.8 or mixed or state["ambiguous"] or conflict}

def route(state: state):
    return "human_review" if state["needs_review"] else END

def find_previous(fact):
    if not LOG.exists():                 # nothing has been reviewed yet
        return None

    previous = None
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():             # skip blank lines
            continue
        entry = json.loads(line)         # text back into a dictionary
        if entry["fact"].strip().lower() == fact.strip().lower():
            previous = entry["chosen"]   # later entries replace earlier ones
    return previous
def human_review(state: state):
    choice = interrupt({"fact": state["fact"], "suggested": state["destination"]})
    entry = {"fact": state["fact"], "suggested": state["destination"], "chosen": choice}

    with LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")
    return {"destination": choice}

graph = StateGraph(state)
graph.add_node("classify",classify)
graph.add_node("validate",validate)
graph.add_node("human_review", human_review)
graph.add_edge(START, "classify")
graph.add_edge("classify", "validate")
graph.add_conditional_edges("validate",route,["human_review",END])
workflow = graph.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    fact = input("Enter a fact: ")
    config = {"configurable": {"thread_id": "1"}}
    output = workflow.invoke({"fact": fact}, config)
    if "__interrupt__" in output:
        print("Review needed. Suggested:", output["destination"])
        choice = input("ontology, rag or prompt? ").strip().lower()
        output = workflow.invoke(Command(resume=choice), config)