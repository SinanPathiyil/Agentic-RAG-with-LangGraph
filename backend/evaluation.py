import os
import sys

# Add parent directory to path so we can import from backend
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ragas import evaluate, RunConfig
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from datasets import Dataset
from agent import run_agent
import pandas as pd
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings

# Import test data from separate file
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))
from tests.test_dataset import TEST_QUERIES, GROUND_TRUTHS

# Setup Ollama for RAGAS evaluation
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# Create Ollama LLM and embeddings for RAGAS
evaluator_llm = LangchainLLMWrapper(Ollama(model=LLM_MODEL, base_url=OLLAMA_URL))
evaluator_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL)

def run_evaluation(test_queries, ground_truths):
    """
    test_queries: List of strings
    ground_truths: List of strings
    """
    results = []
    
    print(f"Running {len(test_queries)} queries...")
    for i, query in enumerate(test_queries, 1):
        print(f"  {i}/{len(test_queries)}: {query[:50]}...")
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
    
    # Evaluate with Ollama
    print("\nEvaluating with RAGAS metrics using Ollama...")
    
    # Set LLM and embeddings for metrics
    for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
        metric.llm = evaluator_llm
        if hasattr(metric, 'embeddings'):
            metric.embeddings = evaluator_embeddings
    
    score = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    
    df = score.to_pandas()
    return score, df

if __name__ == "__main__":
    print("="*80)
    print("STARTING EVALUATION WITH OLLAMA")
    print("="*80)
    
    score, df = run_evaluation(TEST_QUERIES, GROUND_TRUTHS)
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(df)
    print("\n" + "="*80)
    print("AVERAGE SCORES:")
    print("="*80)
    print(df.mean(numeric_only=True))
    
    # Save results
    results_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation_results.csv")
    df.to_csv(results_path, index=False)
    print(f"\n✅ Results saved to {results_path}")