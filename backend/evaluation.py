from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset
from backend.agent import run_agent
import pandas as pd

def run_evaluation(test_queries, ground_truths):
    """
    test_queries: List of strings
    ground_truths: List of strings
    """
    results = []
    
    for query in test_queries:
        agent_result = run_agent(query)
        results.append({
            "question": query,
            "answer": agent_result["answer"],
            "contexts": agent_result["retrieved_contexts"],
        })
    
    # Add ground truths
    for i, res in enumerate(results):
        res["ground_truth"] = ground_truths[i]
        
    dataset = Dataset.from_list(results)
    
    # Evaluate
    score = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )
    
    df = score.to_pandas()
    return score, df

if __name__ == "__main__":
    # Example usage
    test_qs = ["What is the main topic of the document?"]
    truths = ["The main topic is document ingestion and retrieval systems."]
    # Results will depend on ingested docs
    # score, df = run_evaluation(test_qs, truths)
    # print(df)
