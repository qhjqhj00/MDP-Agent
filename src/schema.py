from pydantic import BaseModel, Field
from typing import List

class sub_queries_schema(BaseModel):
    content: list[str] = Field(description="The content of the sub queries")

class refined_evidence_schema(BaseModel):
    content: str = Field(description="The content of the refined evidence")

class relevance_assessment_schema(BaseModel):
    relevant: bool = Field(description="Whether the webpage is relevant to the search intent")

class search_completeness_assessment_schema(BaseModel):
    satisfactory: bool = Field(description="Whether the collected webpage summaries can satisfy the search intent")
    sub_queries: list[str] = Field(description="The content of the sub queries")