import os
from unstructured.partition.pdf import partition_pdf
from langchain_weaviate import WeaviateVectorStore
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.documents import Document
import weaviate

def process_pdf(file_path):
    # Extract elements using unstructured
    # Note: In a real environment, this might require poppler and tesseract
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        extract_images_in_pdf=True,
        extract_image_block_output_dir="data/extracted_images",
        extract_image_block_to_payload=False,
        infer_table_structure=True,
        chunking_strategy="by_title",
        max_characters=1000,
        new_after_n_chars=800,
        combine_text_under_n_chars=200,
    )
    
    docs = []
    for element in elements:
        metadata = element.metadata.to_dict()
        metadata["source"] = file_path
        metadata["type"] = element.category
        
        # Determine content based on category
        if element.category == "Table":
            # For tables, we might have HTML in metadata
            content = element.metadata.text_as_html if hasattr(element.metadata, 'text_as_html') else str(element)
        elif element.category == "Image":
            # Multimodal Strategy:
            # 1. Could use a local VLM (like 'llava') to summarize the image:
            # summary = vlm_client.summarize(element.metadata.image_path)
            # content = f"Image Summary: {summary}"
            # 2. For now, we use the text surrounding the image as context
            content = f"Image Element: {str(element)}"
            if hasattr(element, 'text'):
                content += f" | Text context: {element.text}"
        else:
            content = str(element)
            
        docs.append(Document(page_content=content, metadata=metadata))
    
    return docs

def ingest_to_weaviate(docs):
    weaviate_url = os.getenv("WEAVIATE_URL", "http://localhost:8080")
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    
    import weaviate.classes as wvc
    client = weaviate.connect_to_local()
    embeddings = OllamaEmbeddings(model=embedding_model, base_url=ollama_url)
    
    vector_store = WeaviateVectorStore.from_documents(
        docs, 
        embeddings, 
        client=client, 
        index_name="DocumentRetrieval"
    )
    return vector_store
