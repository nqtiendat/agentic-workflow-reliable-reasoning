# agents.py
import json
from typing import List
# from langchain_openai import ChatOpenAI  
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from classes import RAGState, Claim

# Initialize LLM (Lightweight model as requested)
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm = ChatOllama(
    base_url="http://192.168.10.215:11434",
    model="gpt-oss:20b",
    temperature=0
)

class RetrievalAgent:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """
        Retrieves top-k documents based on semantic similarity.
        Corresponds to Section 4.2.1: Semantic Search.
        """
        docs = self.vectorstore.similarity_search(query, k=k)
        return [d.page_content for d in docs]

class GenerationAgent:
    def generate(self, query: str, contexts: List[str]) -> str:
        """
        Synthesizes an answer based on context.
        Corresponds to Section 4.2.2.
        """
        context_str = "\n\n".join(contexts)
        prompt = ChatPromptTemplate.from_template(
            """You are a helpful assistant. Answer the question based ONLY on the provided context.
            If the answer is not in the context, say so.
            
            Context: {context}
            
            Question: {question}
            
            Answer:"""
        )
        chain = prompt | llm | StrOutputParser()  
        return chain.invoke({"context": context_str, "question": query})

class ClaimExtractionAgent:
    def extract_claims(self, answer: str) -> List[Claim]:
        """
        Decomposes answer into atomic facts.
        Corresponds to Section 4.2.3.
        """
        prompt = ChatPromptTemplate.from_template(
            """Break down the following text into a list of atomic, independent factual claims.
            Return a JSON object with a key 'claims' containing a list of strings.
            
            Text: {text}
            """
        )
        try:  
            chain = prompt | llm | StrOutputParser()  
            response = chain.invoke({"text": answer})   
            response = response.replace("```json", "").replace("```", "")  
            data = json.loads(response)  
            return [Claim(text=c) for c in data.get("claims", [])]  
        except:  
            return [Claim(text=answer)]

class FactVerificationAgent:  
    def verify(self, claims: List[Claim], contexts: List[str]) -> float:  
        """  
        The Core Logic: Entailment Check.  
        Corresponds to Section 4.2.4 and Equation 1.  
        """  
        context_str = "\n".join(contexts)  
          
        total_score = 0  
        for claim in claims:  
            prompt = ChatPromptTemplate.from_template(  
                """You are a strict Fact Checker.  
                  
                Premise (Context): {context}  
                  
                Hypothesis (Claim): {claim}  
                  
                Determine if the Claim is strictly supported by the Premise.  
                Return ONLY a JSON object: {{"status": "Supported" | "Contradicted" | "Unverifiable"}}  
                """  
            )  
            chain = prompt | llm | StrOutputParser()  
            res = chain.invoke({"context": context_str, "claim": claim.text})  
            try:  
                res_clean = res.replace("```json", "").replace("```", "")  
                result = json.loads(res_clean)  
                status = result.get("status", "Unverifiable")  
            except:  
                status = "Unverifiable"  
              
            claim.status = status  
              
            # Scoring logic (1.0 for Supported, 0.0 otherwise)  
            if status == "Supported":  
                claim.verification_score = 1.0  
            else:  
                claim.verification_score = 0.0  
                claim.rationale = "Verification failed."  
              
            total_score += claim.verification_score  
              
        # Equation 1: F = (1/m) * Sum(f_i)  
        if not claims:  
            return 0.0  
        return total_score / len(claims)

class RewriteAgent:  
    def rewrite(self, state: RAGState) -> str:  
        """  
        Reformulates query based on failed verifications.  
        Corresponds to Section 4.2.6.  
        """  
        unsupported = [c.text for c in state.claims if c.verification_score < 1.0]  
          
        prompt = ChatPromptTemplate.from_template(  
            """The previous retrieval failed to support these claims: {unsupported}.  
            The original query was: {original_query}.  
              
            Generate a new, more specific search query to find evidence for the unsupported information.  
            Output ONLY the new query string.  
            """  
        )  
        chain = prompt | llm | StrOutputParser()  
        new_query = chain.invoke({  
            "unsupported": str(unsupported),   
            "original_query": state.original_query  
        })  
        return new_query