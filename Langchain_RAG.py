#Script that Uses GPT2 local model for generating the Answers ,but it was Hallucinating the answers.
import os
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from transformers import pipeline, GPT2Tokenizer
from langchain.llms import HuggingFacePipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

class Configuration:
    PERSIST_DIRECTORY = "./chroma_persist"
    COLLECTION_NAME = "pdf_chunks"
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 200
    MIN_CHUNK_LENGTH = 80
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    TOP_K = 30

class RAGSystem:
    def __init__(self, config: Configuration):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        self.embedding_model = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        self.vectorstore = Chroma(
            collection_name=config.COLLECTION_NAME,
            persist_directory=config.PERSIST_DIRECTORY,
            embedding_function=self.embedding_model,
        )
        # Initialize GPT-2 tokenizer and local pipeline
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        local_pipe = pipeline("text-generation", model="gpt2")
        self.llm = HuggingFacePipeline(pipeline=local_pipe)
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": config.TOP_K}),
            return_source_documents=True,
        )

    def add_document(self, pdf_path: str):
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        chunks = []
        for doc in docs:
            splits = self.text_splitter.split_text(doc.page_content)
            filtered = [chunk for chunk in splits if len(chunk.strip()) >= self.config.MIN_CHUNK_LENGTH]
            chunks.extend(filtered)
        embeddings = self.embedding_model.embed_documents(chunks)
        self.vectorstore.add_texts(
            texts=chunks,
            embeddings=embeddings,
            metadatas=[{"source": os.path.basename(pdf_path)}] * len(chunks),
        )
        logging.info(f"Added {len(chunks)} chunks from {pdf_path}")

    def save_all_chunks_to_file(self, output_file: str):
        all_data = self.vectorstore.get()
        documents = all_data.get("documents", [])
        metadatas = all_data.get("metadatas", [])
        with open(output_file, "w", encoding="utf-8") as f:
            for i, doc in enumerate(documents):
                source = metadatas[i].get("source", "unknown") if i < len(metadatas) else "unknown"
                f.write(f"Chunk {i + 1} (Source: {source}):\n{doc}\n{'-' * 60}\n")
        logging.info(f"Saved {len(documents)} chunks to '{output_file}'")

    def query(self, question: str):
        max_context_length = 1024
        tokens = self.tokenizer.encode(question)
        if len(tokens) > max_context_length:
            tokens = tokens[:max_context_length]
            prompt = self.tokenizer.decode(tokens)
        else:
            prompt = question
        result = self.llm(prompt)
        answer = result[0]["generated_text"] if isinstance(result, list) else result
        logging.info(f"Query: {question}\nAnswer: {answer}")
        return answer


def main():
    config = Configuration()
    rag = RAGSystem(config)
    pdf_files = [
        "/home/nineleaps/Downloads/RAG_practice_database.pdf",
        "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf",
    ]
    for pdf in pdf_files:
        logging.info(f"Indexing {pdf}")
        rag.add_document(pdf)
    rag.save_all_chunks_to_file("all_saved_chunks.txt")
    logging.info("Ready for querying. Type 'exit' to quit.")

    while True:
        query = input("Enter your question: ").strip()
        if query.lower() == "exit":
            break
        if query:
            answer = rag.query(query)
            print(f"Answer: {answer}")

if __name__ == "__main__":
    main()


#Script that uses GPT2 local model for RAG ,the output is
# import os
# import logging
# from langchain_community.document_loaders import PyPDFLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma
# from langchain.chains import RetrievalQA
# from transformers import pipeline, GPT2Tokenizer
# from langchain_huggingface import HuggingFacePipeline 
# from langchain.prompts import PromptTemplate
# import torch 

# # Configure logging
# logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# class Configuration:
#     PERSIST_DIRECTORY = "./chroma_persist"
#     COLLECTION_NAME = "pdf_chunks"
    
#     # --- FIX 1: REDUCED CHUNK SIZES FOR 1024-TOKEN MODEL ---
#     CHUNK_SIZE = 500 
#     CHUNK_OVERLAP = 100
#     MIN_CHUNK_LENGTH = 80
    
#     EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    
#     # --- FIX 2: REDUCED RETRIEVED CHUNKS ---
#     # With a long prompt, only 2-3 chunks can fit into the 1024-token limit.
#     TOP_K = 2
    
#     LLM_MODEL_ID = "gpt2" 

# # Custom Prompt Template to instruct the LLM on how to handle irrelevant questions
# CUSTOM_PROMPT = """
# Use the following pieces of context to answer the user's question. 
# If you cannot find the answer in the provided context, you **must** reply with: 
# "I cannot answer that question based on the provided documents." 
# Do not use any external knowledge.

# Context:
# {context}

# Question: {question}

# Helpful Answer:
# """

# class RAGSystem:
#     def __init__(self, config: Configuration):
#         self.config = config
#         self.text_splitter = RecursiveCharacterTextSplitter(
#             chunk_size=config.CHUNK_SIZE,
#             chunk_overlap=config.CHUNK_OVERLAP,
#         )
#         self.embedding_model = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        
#         # Initialize vector store
#         self.vectorstore = Chroma(
#             collection_name=config.COLLECTION_NAME,
#             persist_directory=config.PERSIST_DIRECTORY,
#             embedding_function=self.embedding_model,
#         )
        
#         # 1. Initialize custom prompt template
#         custom_prompt_template = PromptTemplate(
#             template=CUSTOM_PROMPT, 
#             input_variables=["context", "question"]
#         )

#         # 2. Initialize GPT-2 tokenizer and local pipeline
#         logging.info(f"Loading LLM: {config.LLM_MODEL_ID}...")
#         self.tokenizer = GPT2Tokenizer.from_pretrained(config.LLM_MODEL_ID)
        
#         # Configure pipeline for GPT-2
#         local_pipe = pipeline(
#             "text-generation", 
#             model=config.LLM_MODEL_ID,
#             tokenizer=self.tokenizer,
#             max_new_tokens=256, 
#             pad_token_id=self.tokenizer.eos_token_id 
#         )
#         self.llm = HuggingFacePipeline(pipeline=local_pipe)
        
#         # 3. Use the RetrievalQA chain with the custom prompt
#         self.qa_chain = RetrievalQA.from_chain_type(
#             llm=self.llm,
#             chain_type="stuff",
#             # The retriever is configured to only fetch TOP_K chunks
#             retriever=self.vectorstore.as_retriever(search_kwargs={"k": config.TOP_K}),
#             return_source_documents=True,
#             chain_type_kwargs={"prompt": custom_prompt_template} 
#         )
        
#     def add_document(self, pdf_path: str):
#         if not os.path.exists(pdf_path):
#              logging.error(f"File not found: {pdf_path}. Skipping.")
#              return
             
#         loader = PyPDFLoader(pdf_path)
#         docs = loader.load()
#         chunks = []
#         for doc in docs:
#             # Document splitting uses the newly defined smaller CHUNK_SIZE
#             splits = self.text_splitter.split_text(doc.page_content)
            
#             filtered_chunks = []
#             for chunk_content in splits:
#                 if len(chunk_content.strip()) >= self.config.MIN_CHUNK_LENGTH:
#                     filtered_chunks.append(chunk_content)

#             chunks.extend(filtered_chunks)

#         self.vectorstore.add_texts(
#             texts=chunks,
#             metadatas=[{"source": os.path.basename(pdf_path)}] * len(chunks),
#         )
        
#         self.vectorstore.persist()
#         logging.info(f"Added {len(chunks)} chunks from {pdf_path}. Vectorstore persisted.")

#     def save_all_chunks_to_file(self, output_file: str):
#         all_data = self.vectorstore.get(include=["documents", "metadatas"])
#         documents = all_data.get("documents", [])
#         metadatas = all_data.get("metadatas", [])
#         with open(output_file, "w", encoding="utf-8") as f:
#             for i, doc in enumerate(documents):
#                 source = metadatas[i].get("source", "unknown") if i < len(metadatas) else "unknown"
#                 f.write(f"Chunk {i + 1} (Source: {source}):\n{doc}\n{'-' * 60}\n")
#         logging.info(f"Saved {len(documents)} chunks to '{output_file}'")

#     def query(self, question: str):
#         # The query method now correctly uses the self.qa_chain
#         result = self.qa_chain.invoke({"query": question})
        
#         answer = result.get("result", "An error occurred while generating the answer.")
        
#         logging.info(f"Query: {question}\nAnswer: {answer}")
        
#         return answer.strip()


# def main():
#     config = Configuration()
#     rag = RAGSystem(config)
    
#     # !!! IMPORTANT: REPLACE THESE PATHS WITH ACTUAL VALID PATHS ON YOUR SYSTEM
#     pdf_files = [
#         "/home/nineleaps/Downloads/RAG_practice_database.pdf",
#         "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf",
#     ]
    
#     # --- Check Vector Store Count Fix ---
#     current_count = 0
#     try:
#         current_count = rag.vectorstore._collection.count()
#     except Exception:
#         logging.warning("Could not access Chroma count directly. Assuming 0.")
#     # --- End Check ---
        
    
#     if not os.path.exists(config.PERSIST_DIRECTORY) or current_count == 0:
#         logging.info("Vector store empty or not found. Starting indexing...")
#         # NOTE: If you run this block, the documents will be re-chunked with the new smaller CHUNK_SIZE.
#         for pdf in pdf_files:
#             logging.info(f"Indexing {pdf}")
#             rag.add_document(pdf)
            
#         try:
#             current_count = rag.vectorstore._collection.count() 
#         except:
#              current_count = "N/A"
    
#     logging.info(f"Vector store found at {config.PERSIST_DIRECTORY} with {current_count} chunks. Ready to query.")
        
#     rag.save_all_chunks_to_file("all_saved_chunks.txt")
#     logging.info("Ready for querying. Type 'exit' to quit.")

#     while True:
#         query = input("Enter your question: ").strip()
#         if query.lower() == "exit":
#             break
#         if query:
#             answer = rag.query(query)
#             print(f"\nAnswer: {answer}\n")

# if __name__ == "__main__":
#     main()