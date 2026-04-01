import os
import tempfile

def save_uploaded_files(uploaded_files, target_dir="data"):
    """Saves Streamlit uploaded files to a local directory for LangChain to process."""
    os.makedirs(target_dir, exist_ok=True)
    file_paths = []
    
    for uploaded_file in uploaded_files:
        file_path = os.path.join(target_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_paths.append(file_path)
        
    return file_paths

def cleanup_temp_files(file_paths):
    """Deletes temporary files after processing to save space."""
    for path in file_paths:
        if os.path.exists(path):
            os.remove(path)