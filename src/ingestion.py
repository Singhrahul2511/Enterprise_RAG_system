from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_documents(file_paths):
    """Loads text from multiple file types."""
    documents = []
    for path in file_paths:
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)
        elif path.endswith(".txt"):
            loader = TextLoader(path)
        elif path.endswith(".csv"):
            loader = CSVLoader(path)
        else:
            continue
        documents.extend(loader.load())
    return documents

def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Splits documents into overlapping chunks for context retention."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)