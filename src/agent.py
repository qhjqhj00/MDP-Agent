from langchain_openai import ChatOpenAI
from config import Configuration
from pydantic import BaseModel
from openai import OpenAI

def get_reasoning_agent(config: Configuration) -> tuple[OpenAI, str]:
    llm = OpenAI(
            base_url=config.reasoning_model_base_url,
            api_key=config.reasoning_model_api_key,
        )
    return llm

def get_judge_agent(config: Configuration) -> OpenAI:
    llm = OpenAI(
        base_url=config.judge_model_base_url,
        api_key=config.judge_model_api_key,
    )
    return llm

def get_auxiliary_agent(config: Configuration) -> OpenAI:
    llm = OpenAI(
        base_url=config.auxiliary_model_base_url,
        api_key=config.auxiliary_model_api_key,
    )
    return llm

