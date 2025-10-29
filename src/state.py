from langgraph.graph import add_messages
from typing_extensions import Annotated
import operator
from typing import TypedDict, Optional

class OverallState(TypedDict):
    messages: Annotated[list, add_messages]
    search_intent: Annotated[list, operator.add]
    sub_queries: Annotated[list, operator.add]
    valid_web_pages: Annotated[list, operator.add]
    search_summary: Annotated[list, operator.add]
    status: Annotated[list, operator.add]
    initial_answer: Optional[str] = None
    predicted_answer: Optional[str] = None
    try_count: Annotated[int, operator.add] = 0
    num_web_retrieved: Annotated[int, operator.add] = 0
    num_web_browsed: Annotated[int, operator.add] = 0
    num_sub_queries: Annotated[int, operator.add] = 0
    true_answer: Optional[str] = None
    organized_info: Optional[str] = None
    llm_equivalence: Optional[bool] = None
    token_stats: Optional[dict] = {
        "data_processing": {"input": 0, "output": 0}, 
        "reasoning": {"input": 0, "output": 0}
        }


class Query(TypedDict):
    search_intent: str
    sub_query: str
    search_id: str

class QueryGenerationState(TypedDict):
    search_query: list[Query]
