# classes.py
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class Claim:
    """Represents an atomic fact extracted from the answer."""
    text: str
    verification_score: float = 0.0  # 1.0 = Supported, 0.0 = Not Supported
    rationale: str = ""
    status: str = "Unverified"  # Supported, Contradicted, Unverifiable

@dataclass
class RAGState:
    """Holds the state of the current RAG iteration."""
    query: str
    original_query: str
    retrieved_contexts: List[str] = field(default_factory=list)
    generated_answer: str = ""
    claims: List[Claim] = field(default_factory=list)
    faithfulness_score: float = 0.0
    iteration: int = 0
    feedback_history: List[str] = field(default_factory=list) # Keeps track of what went wrong

    # @property
    def is_faithful(self, threshold: float = 0.8) -> bool:
        return self.faithfulness_score >= threshold