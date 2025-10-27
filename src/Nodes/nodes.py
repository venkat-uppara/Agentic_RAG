""" LangGraph Nodes Module for RAG Workflow."""
from src.state.rag_state import RagState

class RAGNodes:
    """Nodes for Retrieval-Augmented Generation (RAG) workflow."""

    def __init__(self, retrieval, llm):
        """Initializes RAGNodes with retrieval and LLM components.
        
        Args:
            retrieval: The retrieval component for fetching documents.
            llm: The language model component for generating answers.
        """
        self.retrieval = retrieval
        self.llm = llm

    def retrieve_documents(self, state: RagState) -> RagState:
        """Node to retrieve documents based on the input question.
        
        Args:
            state (RagState): The current state containing the question.
        
        Returns:
            RagState: Updated state with retrieved documents.
        """
        documents = self.retrieval.retrieve(state.question)
        state.retrieved_documents = documents
        return state(question=state.question,retrieved_documents=documents)

    def generate_answer(self, state: RagState) -> RagState:
        """Node to generate an answer using the retrieved documents.
        
        Args:
            state (RagState): The current state containing retrieved documents.
        
        Returns:
            RagState: Updated state with the generated answer.
        """
        context = "\n".join([doc.page_content for doc in state.retrieved_documents])
        prompt = f"Question: {state.question}\nContext: {context}\nAnswer:"
        answer = self.llm.generate(prompt)
        state.answer = answer
        return state(question=state.question,retrieved_documents=state.retrieved_documents,answer=answer.content)