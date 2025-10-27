"""Graph Builder Module for Langgraph workflow."""


from langgraph.graph import START, END,StateGraph
from src.state.rag_state import RagState
from src.Nodes.nodes import RAGNodes

class GraphBuilder:
    """Graph Builder for constructing RAG workflow graphs."""

    def __init__(self,retrieval,llm):
        """Initializes the GraphBuilder with retrieval and LLM components.
        Args:
            retrieval: The retrieval component for fetching documents.
            llm: The language model component for generating answers.
        """
        self.nodes=None
        self.graph=None

    def build_graph(self) :
        """Builds the RAG workflow graph.
        
        Returns:
            StateGraph: The constructed state graph for RAG operations.
        """
        # Create state graph 
        builder = StateGraph(RagState)

        # Add nodes to the graph
        builder.add_node("retrieve_documents", self.nodes.retrieve_documents)
        builder.add_node("generate_answer", self.nodes.generate_answer)
        
        # set entry point and exit point
        builder.set_entry(START, "retrieve_documents")
   
        # Add Edges to the graph
        builder.add_edge("retrieve_documents", "generate_answer")   
        builder.set_exit("generate_answer", END)

        # compile the graph
        self.graph = builder.compile()
        """The generated answer for the RAG operation."""
        return self.graph
    
    def run(self, question: str) -> RagState:
        """Runs the RAG workflow graph with the given question.
        
        Args:
            question (str): The input question for RAG.
        
        Returns:
            RagState: The final state after executing the RAG workflow.
        """
        initial_state = RagState(question=question)
        final_state = self.graph.invoke(initial_state)
        return final_state