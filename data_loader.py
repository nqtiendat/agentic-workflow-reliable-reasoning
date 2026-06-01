# data_loader.py
import re
from datasets import load_dataset
from typing import List, Dict

class RagTruthLoader:
    def __init__(self, split="test", limit=10):
        print(f"Loading RagTruth dataset ({split})...")
        # Using the 'wandb/RAGTruth-processed' version for easier structure
        # If this specific path fails, one can use 'future-house/RagTruth' with slight adjustment
        try:
            self.dataset = load_dataset("wandb/RAGTruth-processed", split=split)
        except:
            # Fallback to a generic sample if HF download fails in this env
            print("Warning: Could not load generic RagTruth. Using dummy fallback.")
            self.dataset = [] 
        
        self.limit = limit

    def get_samples(self) -> List[Dict]:
        samples = []
        count = 0
        
        if len(self.dataset) > 0:
            print(f"DEBUG: Dataset columns found: {self.dataset[0].keys()}")

        for row in self.dataset:
            if count >= self.limit:
                break
            
            # --- CẬP NHẬT MAPPING CỘT DỰA TRÊN LOG CỦA BẠN ---
            
            # 1. Lấy câu hỏi từ cột 'query' (Rất rõ ràng)
            question = row.get("query", "")
            
            # 2. Lấy Context từ cột 'context'
            passages = row.get("context", [])
            
            # 3. Lấy đáp án chuẩn từ 'output'
            gold_answer = row.get("output", "")
            
            # --- Validate dữ liệu ---
            # Nếu câu hỏi rỗng hoặc context rỗng thì bỏ qua
            if not question or not passages:
                continue

            # Đảm bảo context luôn là một List
            if isinstance(passages, str):
                passages = [passages]
                
            samples.append({
                "id": str(row.get("id", count)),
                "question": question,
                "passages": passages,
                "gold_answer": gold_answer
            })
            count += 1
            
        return samples

# Helper for the local vector store simulation
from langchain_community.vectorstores import Chroma
# from langchain_community.embeddings import SentenceTransformerEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings

def build_local_vectorstore(passages: List[str]):
    """
    Creates a temporary in-memory VectorStore for a single sample.
    This simulates the 'External Knowledge Base' using the dataset's provided context.
    """
    if not passages:
        passages = ["No context provided."]
        
    # embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    # embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    embeddings = OllamaEmbeddings(
        base_url="http://192.168.10.215:11434",
        model="nomic-embed-text"
    )
    
    # Create ephemeral vectorstore
    vectorstore = Chroma.from_texts(
        texts=passages,
        embedding=embeddings,
        collection_name="temp_rag_context"
    )
    return vectorstore