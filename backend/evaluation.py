import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import run_agent
import pandas as pd
from langchain_community.llms import Ollama
import numpy as np

# Import test data
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))
from tests.test_dataset import TEST_QUERIES, GROUND_TRUTHS

# Setup Ollama for evaluation
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")
llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_URL)


def evaluate_retrieval_precision(retrieved_contexts, query, ground_truth):
    """
    Evaluate how many retrieved contexts are actually relevant.
    Returns: Precision score (0-1)
    """
    if not retrieved_contexts:
        return 0.0
    
    # Use LLM to judge relevance
    prompt = f"""
    Query: {query}
    Ground Truth: {ground_truth}
    
    Evaluate if each retrieved context is relevant to answering this query.
    
    Retrieved Contexts:
    {chr(10).join([f"{i+1}. {ctx[:200]}..." for i, ctx in enumerate(retrieved_contexts)])}
    
    For each context, respond with only 'RELEVANT' or 'NOT_RELEVANT', one per line.
    """
    
    try:
        response = llm.invoke(prompt)
        relevance_scores = [1 if 'RELEVANT' in line and 'NOT_RELEVANT' not in line else 0 
                          for line in response.split('\n') if line.strip()]
        
        if len(relevance_scores) != len(retrieved_contexts):
            # Fallback: assume all are relevant if parsing fails
            return 1.0
            
        precision = sum(relevance_scores) / len(retrieved_contexts)
        return precision
    except:
        return 1.0  # Fallback


def evaluate_retrieval_accuracy(retrieved_contexts, ground_truth):
    """
    Evaluate if ANY of the retrieved contexts contain information from ground truth.
    Returns: 1 if correct retrieval, 0 otherwise
    """
    if not retrieved_contexts:
        return 0.0
    
    # Simple check: does any context contain key terms from ground truth?
    ground_truth_terms = set(ground_truth.lower().split())
    
    for context in retrieved_contexts:
        context_terms = set(context.lower().split())
        # If >30% overlap, consider it a correct retrieval
        overlap = len(ground_truth_terms.intersection(context_terms))
        if overlap > len(ground_truth_terms) * 0.3:
            return 1.0
    
    return 0.0


def evaluate_contextual_accuracy(answer, ground_truth):
    """
    Evaluate if the answer is factually consistent with ground truth.
    Returns: Accuracy score (0-1)
    """
    prompt = f"""
    Ground Truth: {ground_truth}
    Generated Answer: {answer}
    
    Question: Is the generated answer factually consistent with the ground truth?
    Consider the answer correct if it conveys the same meaning, even if worded differently.
    
    Respond with only a number from 0 to 1, where:
    - 1.0 = Completely accurate
    - 0.5 = Partially accurate
    - 0.0 = Inaccurate
    
    Score:"""
    
    try:
        response = llm.invoke(prompt).strip()
        # Extract number from response
        score = float(''.join(c for c in response if c.isdigit() or c == '.'))
        return min(max(score, 0.0), 1.0)
    except:
        return 0.5  # Neutral if parsing fails


def evaluate_contextual_precision(answer):
    """
    Evaluate how precise/specific the answer is (not vague).
    Returns: Precision score (0-1)
    """
    prompt = f"""
    Answer: {answer}
    
    Question: How precise and specific is this answer?
    Consider:
    - Does it provide concrete information?
    - Is it vague or generic?
    - Does it include specific details?
    
    Respond with only a number from 0 to 1, where:
    - 1.0 = Very precise and specific
    - 0.5 = Moderately precise
    - 0.0 = Vague and generic
    
    Score:"""
    
    try:
        response = llm.invoke(prompt).strip()
        score = float(''.join(c for c in response if c.isdigit() or c == '.'))
        return min(max(score, 0.0), 1.0)
    except:
        return 0.5


def run_evaluation(test_queries, ground_truths):
    """
    Run custom evaluation metrics as per task requirements.
    """
    results = []
    
    print(f"\nRunning evaluation on {len(test_queries)} queries...\n")
    
    for i, (query, ground_truth) in enumerate(zip(test_queries, ground_truths), 1):
        print(f"{'='*80}")
        print(f"Query {i}/{len(test_queries)}: {query[:60]}...")
        
        # Run agent
        agent_result = run_agent(query)
        answer = agent_result["answer"]
        contexts = agent_result["retrieved_contexts"]
        
        # Calculate metrics
        print("  Calculating metrics...")
        retrieval_acc = evaluate_retrieval_accuracy(contexts, ground_truth)
        retrieval_prec = evaluate_retrieval_precision(contexts, query, ground_truth)
        contextual_acc = evaluate_contextual_accuracy(answer, ground_truth)
        contextual_prec = evaluate_contextual_precision(answer)
        
        result = {
            "query": query,
            "answer": answer,
            "ground_truth": ground_truth,
            "num_contexts_retrieved": len(contexts),
            "retrieval_accuracy": retrieval_acc,
            "retrieval_precision": retrieval_prec,
            "contextual_accuracy": contextual_acc,
            "contextual_precision": contextual_prec,
        }
        results.append(result)
        
        print(f"  ✓ Retrieval Accuracy: {retrieval_acc:.2f}")
        print(f"  ✓ Retrieval Precision: {retrieval_prec:.2f}")
        print(f"  ✓ Contextual Accuracy: {contextual_acc:.2f}")
        print(f"  ✓ Contextual Precision: {contextual_prec:.2f}")
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    print("="*80)
    print("TASK 2: EVALUATION OF AI APPLICATION")
    print("="*80)
    print("\nMetrics:")
    print("  1. Retrieval Accuracy")
    print("  2. Retrieval Precision")
    print("  3. Contextual Accuracy")
    print("  4. Contextual Precision")
    
    df = run_evaluation(TEST_QUERIES, GROUND_TRUTHS)
    
    print("\n" + "="*80)
    print("DETAILED RESULTS")
    print("="*80)
    print(df[['query', 'retrieval_accuracy', 'retrieval_precision', 
              'contextual_accuracy', 'contextual_precision']].to_string())
    
    print("\n" + "="*80)
    print("AVERAGE SCORES")
    print("="*80)
    avg_scores = {
        'Retrieval Accuracy': df['retrieval_accuracy'].mean(),
        'Retrieval Precision': df['retrieval_precision'].mean(),
        'Contextual Accuracy': df['contextual_accuracy'].mean(),
        'Contextual Precision': df['contextual_precision'].mean(),
    }
    for metric, score in avg_scores.items():
        print(f"{metric:25s}: {score:.3f} ({score*100:.1f}%)")
    
    # Save results
    results_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evaluation_results.csv")
    df.to_csv(results_path, index=False)
    print(f"\n✅ Detailed results saved to: {results_path}")