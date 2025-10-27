"""Rag state definitions for Langgraph. """

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from langchain_core.documents import Document

class RagState(BaseModel):
    """State for Retrieval-Augmented Generation (RAG) operations."""

    question: str = Field(..., description="The input question for RAG.")

    retrieved_documents: List[Document] = Field(
        default_factory=list,
        description="List of documents retrieved from the knowledge base."
    )  
    answer: Optional[str] = Field(
        None,
        description="The generated answer for the RAG operation."
    )