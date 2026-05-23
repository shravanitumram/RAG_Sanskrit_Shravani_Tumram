# code/app.py
import os
import pickle
import faiss
import numpy as np
import torch
import streamlit as st
import re
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

st.set_page_config(page_title="Sanskrit RAG System", layout="wide")
st.title("ॐ Sanskrit Retrieval-Augmented Generation System")
st.write("CPU-Optimized Academic RAG Pipeline")

@st.cache_resource
def load_resources():
    # Load Embedding Model
    embed_mod = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device='cpu')
    
    # Load FAISS index and local text chunks
    faiss_idx = faiss.read_index("sanskrit_index.faiss")
    with open("chunks.pkl", "rb") as f:
        text_chunks = pickle.load(f)
        
    # Load TinyLlama model with CPU optimization params
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float32, 
        low_cpu_mem_usage=True
    )
    
    llm_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=100,
        temperature=0.1, # Drop temperature to 0.1 to stop the model from making up random answers
        do_sample=False  # Turn off random sampling for strict factual extraction
    )
    
    return embed_mod, faiss_idx, text_chunks, llm_pipe

try:
    embedding_model, index, chunks, pipe = load_resources()
except Exception as e:
    st.error("Missing Index files! Please run 'python ingest.py' in your terminal first.")
    st.stop()

def retrieve_context(query, top_k=1):
    # Clean the search term: remove punctuation like '?' so it matches pure text
    clean_query = re.sub(r'[?।|]', '', query).strip()
    
    query_embedding = embedding_model.encode([clean_query])
    distances, indices = index.search(np.array(query_embedding).astype('float32'), top_k)
    
    retrieved_texts = []
    for idx in indices[0]:
        if idx < len(chunks):
            retrieved_texts.append(chunks[idx])
    return "\n".join(retrieved_texts)

# UI Layout
user_input = st.text_input("Enter your Sanskrit Question (in Devanagari):", placeholder="e.g., योगः किम्")

if st.button("Execute RAG Pipeline") and user_input:
    with st.spinner("Retrieving facts & synthesizing response..."):
        
        # Step A: Get the most relevant individual chunk
        context = retrieve_context(user_input, top_k=1)
        
        with st.expander("View Retrieved Context Chunks", expanded=True):
            st.write(context)
        
        # Step B: Simplified Direct Prompt to prevent the model from overthinking
        prompt = f"""<|system|>
You are a helpful assistant. Use the text context below to answer the user question. Keep your answer short and direct.
Context:
{context}
</s>
<|user|>
What does the context text say about: {user_input}
</s>
<|assistant|>
According to the context, """

        # Step C: Generate text
        raw_response = pipe(prompt)[0]['generated_text']
        
        # Extract everything after the assistant marker
        clean_answer = raw_response.split("<|assistant|>\n")[-1].strip()
        
        st.subheader("System Response:")
        st.success(clean_answer)