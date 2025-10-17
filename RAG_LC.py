#Performs Full RAG pipeline Split, Embed, Index, Retrieve, Generate.
import os
import sys
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from typing import List
import torch  # Required for model loading and pipeline

# CONFIGURATION
PDF_PATHS = [
    "/home/nineleaps/Downloads/RAG_practice_database.pdf",
    #We can add more PDFs here
]
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
CHROMA_DB_PATH = "./chroma_db_rags" 
LLM_MODEL_ID = "google/flan-t5-large" 

def load_multiple_pdfs(pdf_paths: List[str]):
    all_docs = []
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"[WARN] PDF not found: {pdf_path}")
            continue
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        all_docs.extend(docs)
    return all_docs

def create_and_persist_index(pdf_paths: List[str], persist_dir=CHROMA_DB_PATH):
    print("[INFO] Loading and indexing PDFs...")
    docs = load_multiple_pdfs(pdf_paths)
    print(f"[INFO] Loaded {len(docs)} documents from all PDFs.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    chunks = [chunk for chunk in chunks if chunk.page_content and len(chunk.page_content.strip()) >= 80]
    print(f"[INFO] Created {len(chunks)} chunks for embeddings.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    vectordb.persist()
    print(f"[INFO] Vector store updated and persisted at: {persist_dir}")

def initialize_llm():
    print(f"Initializing LLM: {LLM_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_ID)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        model_kwargs={
            "max_new_tokens": 256,
            "temperature": 0.01,
            "do_sample": False,
        }
    )
    return HuggingFacePipeline(pipeline=pipe)

def main():
    # Create/update index from PDFs (including new PDFs)
    create_and_persist_index(PDF_PATHS, CHROMA_DB_PATH)

    # Load embeddings and vector store
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vector_store = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Initialize LLM pipeline
    llm = initialize_llm()

    # Build prompt
    system_prompt = (
        "You are an expert Q&A system. Your task is to answer the user's question.\n"
        "CRITICAL RULE: BASE YOUR ANSWER *ENTIRELY* ON THE TEXT PROVIDED IN THE CONTEXT BELOW.\n"
        "DO NOT USE ANY EXTERNAL OR GENERAL KNOWLEDGE.\n"
        "If the context does not contain the answer, you MUST reply with 'I Don't Know. The information is not available in the provided documents.'\n"
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    print("RAG SYSTEM READY. Type 'exit' to quit.")
    while True:
        user_query = input("Ask a question about the PDFs: ").strip()
        if user_query.lower() in ["exit", "quit"]:
            print("Exiting RAG system. Goodbye!")
            break
        if not user_query:
            continue
        try:
            response = rag_chain.invoke({"input": user_query})
            print("FINAL ANSWER:")
            print(response["answer"])
        except Exception as e:
            print(f"\n[Error] Chain execution failed: {e}\n")

if __name__ == "__main__":
    main() 

#


#performs retrieval and generation from an existing vector index.

# import os
# import sys
# from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
# from langchain_huggingface import HuggingFacePipeline 
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma
# from langchain.chains import create_retrieval_chain
# from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain_core.prompts import ChatPromptTemplate
# from typing import List
# import torch # Required for model loading and pipeline

# # CONFIGURATION
# PDF_PATH = "/home/nineleaps/Downloads/RAG_practice_database.pdf"
# EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
# CHROMA_DB_PATH = "./chroma_db_rags" 
# LLM_MODEL_ID = "google/flan-t5-large" 

# # Initialize LLM (The Generator - Flan-T5 Large)
# try:
#     print(f"Initializing LLM: {LLM_MODEL_ID}...")
#     # Load Tokenizer
#     tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
#     # Load Model 
#     model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_ID) 
#     # Create Text Generation Pipeline
#     # Flan-T5 uses the 'text2text-generation' pipeline task
#     pipe = pipeline(
#         "text2text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         device=-1,
#         model_kwargs={
#             "max_new_tokens": 256,  
#             "temperature": 0.01,
#             "do_sample": False, 
#         }
#     )
#     # Integrate the pipeline into LangChain
#     llm = HuggingFacePipeline(pipeline=pipe)
#     print(f"LLM initialized: {LLM_MODEL_ID} via HuggingFacePipeline.")

# except Exception as e:
#     print(f"\nERROR: Could not initialize Flan-T5 LLM: {e}")
#     print("Please ensure you have installed all required packages (transformers, torch) and have sufficient RAM/VRAM.")
#     sys.exit(1)
# # Load Embeddings & Vector Store (The Retriever)
# try:
#     # Load the embedding model (used to convert query into a vector)
#     embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
#     # Load the existing ChromaDB instance from the saved path
#     # If the database does not exist, you would need to recreate it using the chunks.
#     vector_store = Chroma(
#         persist_directory=CHROMA_DB_PATH,
#         embedding_function=embeddings
#     )
#     # Create the retriever component (will search the vector store)
#     retriever = vector_store.as_retriever(search_kwargs={"k": 3})
#     print(f"ChromaDB loaded from {CHROMA_DB_PATH} and Retriever configured.")
# except Exception as e:
#     print(f"ERROR: Could not load vector store or retriever: {e}")
#     sys.exit(1)
# #the Retrieval Chain (The Synthesis) 
# system_prompt= (
#     "You are an expert Q&A system. Your task is to answer the user's question. \n"
#     "CRITICAL RULE: BASE YOUR ANSWER *ENTIRELY* ON THE TEXT PROVIDED IN THE CONTEXT BELOW. \n"
#     "DO NOT USE ANY EXTERNAL OR GENERAL KNOWLEDGE. \n"
#     "If the context does not contain the answer, you MUST reply with 'I Don't Know .The information is not available in the provided documents. \n"
#     "Context: {context}"
# )
# prompt = ChatPromptTemplate.from_messages(
#     [
#         ("system", system_prompt),
#         ("human", "{input}"),
#     ]
# )
# document_chain = create_stuff_documents_chain(llm, prompt)
# rag_chain = create_retrieval_chain(retriever, document_chain)
# # Interactive Query Loop
# print(f"RAG SYSTEM ACTIVE (LLM: {LLM_MODEL_ID} | DB: ChromaDB). Type 'exit' to quit.")
# while True:
#     user_query = input("Ask a question about the PDF: ")
#     if user_query.lower() in ["exit", "quit"]:
#         print("Exiting RAG system. Goodbye!")
#         break
#     if not user_query.strip():
#         continue

#     try:
#         # Invoke the RAG chain
#         response = rag_chain.invoke({"input": user_query})
#         # LangChain standardizes the response to response["answer"]
#         print("FINAL ANSWER:")
#         print(response["answer"])
#     except Exception as e:
#         print(f"\n[Error] Chain execution failed: {e}\n")