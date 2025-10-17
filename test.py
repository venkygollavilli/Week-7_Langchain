# sentence="My name is Venky."
# lower_sentence=sentence.lower()
# print(lower_sentence)

# sentence_list=["My name is Venky", "I work at Nineleaps", "I love coding"]
# lower_sentence_list=[s.lower() for s in sentence_list]
# print(lower_sentence_list)
#Code for RAG with RetrievalQA...
import os
import sys
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
import torch

# CONFIGURATION
PDF_PATH = [
    "/home/nineleaps/Downloads/RAG_practice_database.pdf",
    "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf"
]
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
CHROMA_DB_PATH = "./chroma_db_rags"
LLM_MODEL_ID = "google/flan-t5-large"

# Load multiple PDFs and combine documents
def load_multiple_pdfs(pdf_paths):
    all_docs = []
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"[WARN] PDF not found: {pdf_path}")
            continue
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        all_docs.extend(docs)
    return all_docs

# Build the index and persist
def create_and_persist_index(pdf_paths, persist_dir=CHROMA_DB_PATH):
    print("[INFO] Loading multiple PDFs...")
    docs = load_multiple_pdfs(pdf_paths)
    print(f"[INFO] Loaded {len(docs)} documents from all PDFs.")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    chunks = [c for c in chunks if c.page_content and len(c.page_content.strip()) >= 80]
    print(f"[INFO] Created {len(chunks)} chunks.")
    
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    vectordb.persist()
    print(f"[INFO] Indexing complete and persisted at {persist_dir}")

# Initialize LLM and HuggingFace Pipeline with generation parameters
def initialize_llm():
    print(f"Initializing LLM: {LLM_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_ID)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_new_tokens=512,
        do_sample=False,
        num_beams=6,
        no_repeat_ngram_size=4,
        repetition_penalty=1.15,
        length_penalty=1.2,
    )
    return HuggingFacePipeline(pipeline=pipe)

def main():
    # Create index from PDFs
    create_and_persist_index(PDF_PATH, CHROMA_DB_PATH)

    # Initialize embeddings, vector store, retriever
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vector_store = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Initialize LLM pipeline
    llm = initialize_llm()

    # Define prompt template
    RAG_PROMPT = """Answer ONLY using the provided context. If the answer is not fully supported by the context, reply exactly: I don't know.

Context:
{context}

Question: {question}
Answer in 5–8 complete sentences using specific facts from the context. Do not use outside knowledge.
"""
    prompt = PromptTemplate(input_variables=["context", "question"], template=RAG_PROMPT)

    # Create RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )

    print("RAG System Ready. Type 'exit' to quit.")
    while True:
        user_input = input("Ask a question about the PDF: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting.")
            break
        response = qa_chain.invoke({"query": user_input})
        print("\nAnswer:", response["result"].strip())
        sources = sorted({os.path.basename(doc.metadata.get("source", "")) for doc in response["source_documents"]})
        print(f"Sources: {sources}")

if __name__ == "__main__":
    main()
