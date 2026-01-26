import os
from typing import List, TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_weaviate import WeaviateVectorStore
from langchain_community.embeddings import OllamaEmbeddings
import weaviate

# Define State
class AgentState(TypedDict):
    query: str
    sub_questions: List[str]
    retrieved_contexts: List[str]
    answer: str

# Environment variables
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# LLM setup
llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_URL)
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL)

# Vector Store setup (Internal retrieval function)
def get_retriever():
    client = weaviate.connect_to_local()
    vector_store = WeaviateVectorStore(client=client, index_name="DocumentRetrieval", text_key="text", embedding=embeddings)
    return vector_store.as_retriever()

# Node 1: Decompose Query
def decompose_query(state: AgentState):
    prompt = ChatPromptTemplate.from_template(
        """You are a query decomposition expert. Break down the following complex query into 2-4 simple, atomic sub-questions.

Rules:
1. Each sub-question should address ONE specific aspect
2. Sub-questions should be independent and answerable separately
3. Together, they should cover all aspects of the original query
4. Format: Return ONLY the sub-questions, one per line, numbered

Original Query: {query}

Sub-questions:
1."""
    )
    chain = prompt | llm
    response = chain.invoke({"query": state["query"]})
    
    # Better parsing
    lines = response.strip().split('\n')
    sub_qs = []
    
    for line in lines:
        line = line.strip()
        # Remove numbering, bullets, dashes
        line = line.lstrip('0123456789.-•*) ')
        if len(line) > 10 and '?' in line:  # Must be a question
            sub_qs.append(line)
    
    # If decomposition failed or only got 1 question, manually decompose
    if len(sub_qs) <= 1:
        # Fallback: Try to split compound questions
        query = state["query"]
        if " and " in query.lower():
            parts = query.split(" and ")
            sub_qs = [p.strip() + "?" if not p.strip().endswith("?") else p.strip() for p in parts]
        else:
            # Last resort: use original query
            sub_qs = [query]
    
    print(f"🔍 Decomposed into {len(sub_qs)} sub-questions: {sub_qs}")
    return {"sub_questions": sub_qs}

# Node 2: Retrieve Contexts
def retrieve_contexts(state: AgentState):
    retriever = get_retriever()
    all_contexts = []
    
    print(f"\n📚 Retrieving contexts for {len(state['sub_questions'])} sub-questions...")
    for i, sub_q in enumerate(state["sub_questions"], 1):
        print(f"  {i}. {sub_q[:60]}...")
        docs = retriever.invoke(sub_q)
        contexts_for_subq = [doc.page_content for doc in docs]
        print(f"     → Retrieved {len(contexts_for_subq)} contexts")
        all_contexts.extend(contexts_for_subq)
    
    # Deduplicate contexts while preserving order
    seen = set()
    unique_contexts = []
    for ctx in all_contexts:
        if ctx not in seen:
            seen.add(ctx)
            unique_contexts.append(ctx)
    
    print(f"\n✅ Total unique contexts: {len(unique_contexts)}")
    return {"retrieved_contexts": unique_contexts}

# Node 3: Synthesize Answer
def synthesize_answer(state: AgentState):
    prompt = ChatPromptTemplate.from_template(
        "You are an expert assistant. Use the following retrieved contexts to answer the user's query.\n"
        "If the answer is not in the context, say you don't know.\n"
        "Contexts:\n{contexts}\n\n"
        "User Query: {query}\n"
        "Answer:"
    )
    chain = prompt | llm
    contexts_str = "\n---\n".join(state["retrieved_contexts"])
    response = chain.invoke({"query": state["query"], "contexts": contexts_str})
    return {"answer": response}

# Build Graph
builder = StateGraph(AgentState)
builder.add_node("decompose", decompose_query)
builder.add_node("retrieve", retrieve_contexts)
builder.add_node("synthesize", synthesize_answer)

builder.set_entry_point("decompose")
builder.add_edge("decompose", "retrieve")
builder.add_edge("retrieve", "synthesize")
builder.add_edge("synthesize", END)

graph = builder.compile()

def run_agent(query: str):
    initial_state = {
        "query": query,
        "sub_questions": [],
        "retrieved_contexts": [],
        "answer": ""
    }
    result = graph.invoke(initial_state)
    return result
