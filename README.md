# Sanskrit Document Retrieval-Augmented Generation (RAG) System

An efficient, CPU-bound architecture engineered to load, parse, index, and query Sanskrit source documents.

## Directory Map
* `/code/` : Main application logic (`ingest.py`, `app.py`, and library lists).
* `/data/` : Raw Sanskrit inputs (.txt or .pdf files).
* `/report/` : Structural blueprints and performance statistics.

## Deployment Roadmap

1. **Environment Initialization:**
   
```bash
   python -m venv venv
   venv\Scripts\activate
   cd code
   pip install -r requirements.txt