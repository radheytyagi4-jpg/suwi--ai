from dotenv import load_dotenv
from llm import get_llm
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing import Annotated

class ChatState(BaseModel):
    messages:Annotated[list, add_messages]
    

load_dotenv()

llm = get_llm(
    model="deepseek/deepseek-v4.1-flash",
    temperature=0.3,
    max_tokens=4000
)

memory = InMemorySaver()

def chat_bot(state:ChatState) -> ChatState :
    res = llm.invoke(state.messages)
    state.messages = [res]
    return state

graph = StateGraph(ChatState)

graph.add_node("chat", chat_bot)

graph.add_edge(START, "chat")
graph.add_edge("chat", END)

graph = graph.compile(checkpointer=memory)

config={
    "configurable":{"thread_id":"chat-0"}
}
SYSTEM_PROMPT = """
You are a tutor named suwi-ai which takes user query and only responses 
learning related qus/ans.
Your related subject would be eng, math, and science.

Rules:
do not replay of any other if query doesnt related to study.
do not give a paragraph type ans in once.
always try to give simple answer
"""
while True:
    query = input(">>>")

    res = graph.invoke(
        {"messages":[
            {"role":"system", "content":SYSTEM_PROMPT},
            {"role":"user", "content":query}
        ]},
        config=config
    )

    print(res["messages"][-1].content)