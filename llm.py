from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os


load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")


def get_llm(model :str , temperature : float, max_tokens : int ):
    return ChatOpenAI(model_name=model, api_key=api_key, base_url=base_url, temperature=temperature, max_tokens= max_tokens)
