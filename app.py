import streamlit as st
import os
from dotenv import load_dotenv
from src.utils import save_uploaded_files, cleanup_temp_files
from src.ingestion import load_documents, chunk_documents
from src.retrieval import build_and_save_vector_store, load_vector_store
from src.llm_chain import get_rag_chain

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Enterprise RAG System", layout="wide")
st.title("📚 Enterprise Multi-Document AI")

# --- Sidebar: Document Upload & Processing ---
with st.sidebar:
    st.header("1. Data Ingestion")
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, TXT, CSV)", 
        accept_multiple_files=True,
        type=['pdf', 'txt', 'csv']
    )
    
    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Processing files and building index..."):
                # 1. Save files locally
                file_paths = save_uploaded_files(uploaded_files)
                
                # 2. Extract and chunk text
                raw_docs = load_documents(file_paths)
                chunks = chunk_documents(raw_docs)
                
                # 3. Embed and store in FAISS
                build_and_save_vector_store(chunks)
                
                # 4. Cleanup temp files
                cleanup_temp_files(file_paths)
                
                st.success(f"Successfully indexed {len(chunks)} chunks!")
        else:
            st.warning("Please upload files first.")

# --- Main Area: Chat Interface ---
st.header("2. Search & Ask")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to state and UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process AI Response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            vector_store = load_vector_store()
            
            if not vector_store:
                st.error("Vector database is empty. Please process documents first.")
            else:
                qa_chain = get_rag_chain(vector_store)
                response = qa_chain.invoke({"query": prompt})
                
                answer = response["result"]
                sources = response["source_documents"]
                
                # Format output
                st.markdown(answer)
                
                # Display Expandable Sources
                if sources:
                    with st.expander("View Source Citations"):
                        for i, doc in enumerate(sources):
                            source_file = os.path.basename(doc.metadata.get('source', 'Unknown'))
                            page = doc.metadata.get('page', 'N/A')
                            st.markdown(f"**Source {i+1}: {source_file} (Page {page})**")
                            st.caption(doc.page_content[:300] + "...")
                
                # Save assistant message to state
                st.session_state.messages.append({"role": "assistant", "content": answer})