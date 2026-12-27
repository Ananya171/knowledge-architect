from typing import Literal,TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel

load_dotenv()

class Decision(BaseModel):
    destination:Literal["ontology", "rag", "prompt"]
    reason:str

class state(TypedDict):

    fact:str
    destination:str
    reason:str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(Decision)

RULES = """Decide where a fact belongs.
ontology: stable types of things and how they connect.
rag: detailed or changing information that is looked up when needed, including organisation policies, limits, fees and eligibility criteria.
prompt: an instruction about how the agent itself must behave.
A rule that applies to people (students, staff, customers) is not a prompt rule."""

def classify(state:state):
    res = llm.invoke([("system",RULES),("human",state["fact"])])
    return {"destination":res.destination,"reason":res.reason}

graph = StateGraph(state)
graph.add_node("classify",classify)
graph.add_edge(START, "classify")
graph.add_edge("classify", END)
workflow = graph.compile()

if __name__ == "__main__":
    fact = input("Enter a fact: ")
    output = workflow.invoke({"fact": fact})
    print(output["destination"], "-", output["reason"])