# benchmark.py
from data_loader import RagTruthLoader, build_local_vectorstore
from workflow import AgenticRAGPipeline
import pandas as pd

def run_benchmark():
    # 1. Load Data
    loader = RagTruthLoader(split="test", limit=5) # Run 5 samples for demo speed
    samples = loader.get_samples()
    
    results = []

    print(f"\nStarting Benchmark on {len(samples)} samples...\n")

    for sample in samples:
        print(f"Processing ID: {sample['id']}")
        
        # 2. Build Sample-Specific Knowledge Base
        # We index the 'passages' from the dataset to simulate the RAG source
        vs = build_local_vectorstore(sample['passages'])
        
        # 3. Initialize Pipeline
        pipeline = AgenticRAGPipeline(vectorstore=vs)
        
        # 4. Run Agentic Loop
        final_state = pipeline.run(sample['question'])
        
        # 5. Record Metrics
        results.append({
            "id": sample['id'],
            "question": sample['question'],
            "final_answer": final_state.generated_answer,
            "iterations": final_state.iteration,
            "final_faithfulness": final_state.faithfulness_score,
            "faithful_bool": final_state.is_faithful(0.8)
        })
        
        # Cleanup vectorstore
        vs.delete_collection()

    # 6. Summary Stats
    df = pd.DataFrame(results)
    print("\n=== Benchmark Results ===")
    print(df[["id", "iterations", "final_faithfulness", "faithful_bool"]])
    print(f"\nAverage Faithfulness: {df['final_faithfulness'].mean():.2f}")
    print(f"Avg Iterations: {df['iterations'].mean():.2f}")

    filename = "benchmark_results_ollama.csv"
    df.to_csv(filename, index=False)
    print(f"\n[DONE] Results saved to {filename}")

if __name__ == "__main__":
    run_benchmark()