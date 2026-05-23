# code/ingest.py
import os
import re
import pickle
import faiss
import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Phase 3 & 4: Load and Clean Document Text
def load_and_clean_documents(folder_path):
    all_text = ""
    print("Reading files from data directory...")
    
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        
        if file.endswith(".pdf"):
            reader = PdfReader(file_path)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    all_text += text + "\n"
        elif file.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                all_text += f.read() + "\n"
                
    # Phase 4 Text Cleaning: Strip excessive whitespaces but preserve Sanskrit punctuation
    cleaned_text = re.sub(r'\s+', ' ', all_text)
    return cleaned_text.strip()

def main():
    raw_text = load_and_clean_documents("../data")
    if not raw_text:
        print("Error: No text extracted. Check if your documents are in the /data folder.")
        return
        
    print("Documents successfully loaded and cleaned.")

    # Phase 5: Split Text Into Chunks
    # Sanskrit uses deep compound words; 400 characters with 80 overlap keeps concepts intact
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        separators=["||", "|", "\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_text(raw_text)
    print(f"Total Chunks Created: {len(chunks)}")

    # Phase 6: Load Embedding Model (CPU-optimized)
    print("Loading multilingual embedding model...")
    embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device='cpu')

    # Generate Numerical Vectors
    print("Generating vector embeddings... (This may take a moment)")
    embeddings = embedding_model.encode(chunks, show_progress_bar=True)

    # Phase 7: Store in FAISS Database
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    # Save FAISS index file locally
    faiss.write_index(index, "sanskrit_index.faiss")
    print("FAISS index created and saved as 'sanskrit_index.faiss'.")

    # Phase 8: Save Text Chunks for reference matching
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print("Text chunks mapped and saved as 'chunks.pkl'.")

if __name__ == "__main__":
    main()