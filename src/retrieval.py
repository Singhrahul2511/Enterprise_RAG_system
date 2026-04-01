import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

VECTOR_STORE_PATH = "vectorstore"

def get_embedding_model():
    """Initializes the local SentenceTransformer embedding model."""
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def build_and_save_vector_store(chunks):
    """Embeds chunks and saves the FAISS index locally."""
    embeddings = get_embedding_model()
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    vector_store.save_local(VECTOR_STORE_PATH)
    return vector_store

def load_vector_store():
    """Loads the persisted FAISS index from disk."""
    embeddings = get_embedding_model()
    if os.path.exists(VECTOR_STORE_PATH) and os.listdir(VECTOR_STORE_PATH):
        return FAISS.load_local(VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True)
    return None