# main.py
from workflow import AgenticRAGPipeline
from data_loader import build_local_vectorstore

def main():
    # Example from Paper (Table 5) or similar difficult query
    # "Who wrote The Tale of Kieu?"
    
    query = "Who wrote The Tale of Kieu and in which century?"
    
    # Dummy context that has the answer but maybe requires specific querying
    # We include a distractor to see if it filters correctly
    dummy_contexts = [
        "The Tale of Kieu is an epic poem in Vietnamese literature.",
        "It was written by Nguyen Du.",
        "Some sources say it was written in the 15th century (Incorrect).",
        "Historians confirm Nguyen Du wrote The Tale of Kieu in the early 19th century.",
    ]
    
    print("Initializing Local Knowledge Base...")
    vs = build_local_vectorstore(dummy_contexts)
    
    pipeline = AgenticRAGPipeline(vectorstore=vs)
    
    print(f"\nStarting Pipeline for Query: {query}\n")
    final_state = pipeline.run(query)
    
    print("\n=== Final Result ===")
    print(f"Answer: {final_state.generated_answer}")
    print(f"Faithfulness: {final_state.faithfulness_score}")
    print(f"Iterations: {final_state.iteration}")
    
    # Cleanup
    vs.delete_collection()

if __name__ == "__main__":
    main()