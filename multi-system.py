from dotenv import load_dotenv
from llm import get_llm
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain.agents import create_agent
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal
from langchain.tools import tool


load_dotenv()

class FlowState(BaseModel):
    # messages: Annotated[list, add_messages]
    question: str = Field(description = "User asked the query")
    category: Literal["coding", "weather", "google_search"] =Field(default="google_search")
    answer: str = Field(default="")


class QuestionCategory(BaseModel):
    category: Literal["coding", "weather", "google_search"] =Field(default="google_search", description="Question Category")


llm = get_llm(
    model="deepseek/deepseek-v4.1-flash",
    temperature=0.3,
    max_tokens=4000
)

memory = InMemorySaver()

def check_question_category(state:FlowState) -> FlowState:
    st_llm = llm.with_structured_output(QuestionCategory)
    res = st_llm.invoke(f"I want to know the category of this question : {state.question}. if you are not sure then just give (google_search) as a category")
    state.category = res.category
    # print(res)

    return state

flow = FlowState(question="what is the tempreture of delhi?")
check_question_category(flow)

def route(state: FlowState) -> Literal["coding", "weather", "google_search"]:
    return state.category


def coding(state: FlowState) -> FlowState:
    res = llm.invoke(f"You are a coding expert : {state.question}")
    state.answer = res.content
    return state

def weather(state: FlowState) -> FlowState:
    res = weather_agent.invoke({"messages":[
        {"role":"user", "content":state.question}
    ]})
    state.answer = res["messages"][-1].content
    return state

def google_search(state: FlowState) -> FlowState:
    res = google_agent.invoke({"messages":[
        {"role":"user", "content":state.question}
    ]})
    state.answer = res["messages"][-1].content
    return state

graph = StateGraph(FlowState)

graph.add_node("check_question_category", check_question_category)
graph.add_node("coding", coding)
graph.add_node("weather", weather)
graph.add_node("google_search", google_search)

graph.add_edge(START, "check_question_category")
graph.add_conditional_edges("check_question_category", route)
graph.add_edge("coding", END)
graph.add_edge("weather", END)
graph.add_edge("google_search", END)

config={
    "configurable":{
        "thread_id":"chuuuu"
    }
}

graph = graph.compile(checkpointer=memory)


# print(response)


### agents

search = GoogleSerperAPIWrapper(serper_api_key="0c9fb20f81243147ab43b8db173fad790b0a80b9")
tools = [search.run]

google_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are an agent and can search question on Google."
)

@tool
def get_weather(city:str):
    """
    it can provide the real time weather details for any city
    """
    print(f"the weather of {city} is ---")

weather_agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="You are an agent and can provide the weather info"
)

response = graph.invoke({"question":"what is the weather of mumbai?"}, config)


