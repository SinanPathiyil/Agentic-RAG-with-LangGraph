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
    client = weaviate.Client(url=WEAVIATE_URL)
    vector_store = WeaviateVectorStore(client=client, index_name="DocumentRetrieval", text_key="text", embedding=embeddings)
    return vector_store.as_retriever()

# Node 1: Decompose Query
def decompose_query(state: AgentState):
    prompt = ChatPromptTemplate.from_template(
        "Decompose the following complex user query into 2-3 simple, atomic sub-questions that need to be answered to address the query fully.\n"
        "Query: {query}\n"
        "Return the sub-questions as a bulleted list."
    )
    chain = prompt | llm
    response = chain.invoke({"query": state["query"]})
    # Parse sub-questions (simple split for demonstration)
    sub_qs = [q.strip() for q in response.split("\n") if q.strip() and (q.strip().startswith("-") or q.strip()[0].isdigit())]
    if not sub_qs: sub_qs = [state["query"]]
    return {"sub_questions": sub_qs}

# Node 2: Retrieve Contexts
def retrieve_contexts(state: AgentState):
    retriever = get_retriever()
    all_contexts = []
    for sub_q in state["sub_questions"]:
        docs = retriever.get_relevant_documents(sub_q)
        all_contexts.extend([doc.page_content for doc in docs])
    
    # Deduplicate contexts
    unique_contexts = list(set(all_contexts))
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
