import os
import sys
import shutil
from typing import List

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings 

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.documents import Document # Necessary import for type hinting

from pinecone import Pinecone as PineconeClient # Alias for the client
from langchain_pinecone import Pinecone

#  CONFIGURATION 
PDF_PATH = "/home/nineleaps/Downloads/RAG_practice_database.pdf"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
PINECONE_INDEX_NAME = "rag-practice-index"
PINECONE_REGION = "us-east-1" 

# LLM Config (Flan-T5 Base is stable for local CPU use)
LLM_MODEL_ID = "google/flan-t5-base" 
CHUNK_SIZE = 650     # Large enough to maintain context
CHUNK_OVERLAP = 50
K_CHUNKS = 2     # Number of top chunks to retrieve
#  HELPER: Function to build or connect to the Pinecone Index
def connect_or_create_pinecone_index(index_name: str, documents: List[Document], embeddings) -> Pinecone:
    """Initializes Pinecone, connects to the index, or creates it if missing."""
    
    try:
        # Initialize Pinecone Client (Authenticates using API Key from env)
        pc = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to initialize Pinecone Client. Check PINECONE_API_KEY. Details: {e}")
        sys.exit(1)
    #  Get the list of all index names (FIXED SYNTAX)
    # The modern client returns an object where .names is no longer correct.
    existing_indexes = [index['name'] for index in pc.list_indexes()]
    # Check if index exists and handle initialization
    if index_name not in existing_indexes:
        print(f"Index '{index_name}' not found. Creating and indexing {len(documents)} documents...")
        # Index Creation Logic
        pc.create_index(
            name=index_name,
            dimension=1024, 
            metric='cosine',
            spec={"serverless": {"cloud": "aws", "region": PINECONE_REGION}} 
        )
        # Embed and upload data to the new index
        vectorstore = Pinecone.from_documents(
            documents=documents, 
            embedding=embeddings, 
            index_name=index_name
        )
        print(f" Documents indexed and uploaded to '{index_name}'.")
    else:
        print(f" Connecting to existing Pinecone index '{index_name}'...")
        # Connect to the existing index
        vectorstore = Pinecone.from_existing_index(
            index_name=index_name, 
            embedding=embeddings
        ) 
    return vectorstore
# Initialize LLM (Flan-T5 Base)
try:
    print(f"Initializing LLM: {LLM_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_ID) 
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1, # CPU
        model_kwargs={
            "max_new_tokens": 512,  
            "temperature": 0,
            "do_sample": False, 
        }
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("LLM initialized via HuggingFacePipeline.")

except Exception as e:
    print(f"\nERROR: Could not initialize Flan-T5 LLM: {e}")
    sys.exit(1)
# 2. Data Preparation (Load & Split)
try:
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    final_chunks = splitter.split_documents(pages)
    # Initialize Embedding Model
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    print(f"Document split into {len(final_chunks)} chunks.")
    
except Exception as e:
    print(f"ERROR: Data loading/splitting failed: {e}")
    sys.exit(1)
# 3. Pinecone Vector Store Connection 
# This will connect or create the index and upload the documents if needed.
vector_store = connect_or_create_pinecone_index(PINECONE_INDEX_NAME, final_chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": K_CHUNKS})
print(f" Retriever configured (k={K_CHUNKS}).")
# 4. Define and Run the RAG Chain
system_prompt = (
    "You are an expert Q&A system. Your task is to answer the user's question. \n"
    "CRITICAL RULE: BASE YOUR ANSWER *ENTIRELY* ON THE TEXT PROVIDED IN THE CONTEXT BELOW. \n"
    "DO NOT USE ANY EXTERNAL OR GENERAL KNOWLEDGE. \n"
    "If the context does not contain the answer, you MUST reply with 'I Don't Know. The information is not available in the provided documents.' \n"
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
# Interactive Query Loop
print(f"RAG SYSTEM ACTIVE (LLM: {LLM_MODEL_ID} | DB: Pinecone). Type 'exit' to quit.")
while True:
    user_query = input("Ask a question about the PDF: ")
    
    if user_query.lower() in ["exit", "quit"]:
        print("Exiting RAG system. Goodbye!")
        break
    if not user_query.strip():
        continue
    try:
        response = rag_chain.invoke({"input": user_query})
        
        print("FINAL ANSWER:")
        print(response["answer"].strip())
        
    except Exception as e:
        print(f"\n[Error] Chain execution failed: {e}\n")