# workflow.py
from classes import RAGState
from agents import (
    RetrievalAgent, 
    GenerationAgent, 
    ClaimExtractionAgent, 
    FactVerificationAgent, 
    RewriteAgent
)
import time

class AgenticRAGPipeline:
    def __init__(self, vectorstore):
        # Initialize agents
        self.retriever = RetrievalAgent(vectorstore)
        self.generator = GenerationAgent()
        self.extractor = ClaimExtractionAgent()
        self.verifier = FactVerificationAgent()
        self.rewriter = RewriteAgent()
        
        # Hyperparameters (from Paper)
        self.tau_faith = 0.8 # Strict threshold (Paper uses 1.0 or high value)
        self.max_iterations = 3

    def run(self, query: str) -> RAGState:
        # Initialize State
        state = RAGState(query=query, original_query=query)
        
        # FVFL Loop (Algorithm 1)
        for t in range(self.max_iterations):
            state.iteration = t + 1
            print(f"--- Iteration {t+1} (Query: '{state.query}') ---")
            
            # 1. Retrieval
            state.retrieved_contexts = self.retriever.retrieve(state.query)
            
            # 2. Generation
            state.generated_answer = self.generator.generate(state.query, state.retrieved_contexts)
            print(f"  [Gen] Answer: {state.generated_answer[:100]}...")
            
            # 3. Claim Extraction
            state.claims = self.extractor.extract_claims(state.generated_answer)
            print(f"  [Ext] Extracted {len(state.claims)} claims.")
            
            # 4. Fact Verification
            state.faithfulness_score = self.verifier.verify(state.claims, state.retrieved_contexts)
            print(f"  [Ver] Faithfulness Score: {state.faithfulness_score:.2f}")
            
            # 5. Decision Controller
            if state.is_faithful(self.tau_faith):
                print("  [Dec] Threshold met. Accepted.")
                return state
            
            # 6. Revision (if not last iteration)
            if t < self.max_iterations - 1:
                print("  [Dec] Threshold failed. Triggering Rewrite Agent...")
                new_query = self.rewriter.rewrite(state)
                state.query = new_query
            else:
                print("  [Dec] Max iterations reached. Returning best effort.")
        
        return state