import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

def get_rag_chain(vector_store):
    """Constructs the RAG pipeline using Google's Gemini API."""
    
    # Initialize the current-generation Gemini model
    # Changed from 1.5 to 2.5 to fix the 404 deprecation error
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0.1, 
        google_api_key=os.environ.get("GOOGLE_API_KEY")
    )
    
    # Custom prompt to enforce source adherence
    prompt_template = """
    You are a highly capable enterprise AI assistant. Use the following pieces of retrieved context to answer the question.
    If you don't know the answer based on the context, say "I cannot find the answer in the provided documents." Do not make up information.
    
    Context: {context}
    
    Question: {question}
    
    Answer clearly and concisely.
    """
    
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    
    # Set up the chain with source documents returned
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}), 
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain