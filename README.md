---
title: RAG Interview Assistant
emoji: 🤖
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# AI/ML Interview RAG Assistant

A complete Retrieval-Augmented Generation (RAG) application for Data Science and Machine Learning interview preparation.

Upload your study documents and ask questions — the app retrieves the most relevant chunks and generates grounded answers using OpenAI or Groq LLMs.

## Features

- Upload TXT, PDF, CSV, DOCX files
- FAISS vector store for fast similarity search
- Multiple LLM support: OpenAI (GPT-4o, GPT-3.5) and Groq (Llama, Mixtral, Gemma)
- Adjustable chunk size, overlap, temperature, and retrieval k
- Source citations shown with every answer

## Tech Stack

- Python 3.11+
- LangChain
- FAISS
- Sentence Transformers (all-MiniLM-L6-v2)
- Gradio
- OpenAI API / Groq API

## Project Structure

```
project_root/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── uploads/          ← created at runtime
├── vector_store/     ← created at runtime
└── src/
    ├── __init__.py
    ├── document_loader.py
    ├── embeddings.py
    ├── vector_database.py
    ├── rag_pipeline.py
    └── utils.py
```

## Local Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Create virtual environment

Windows:
```powershell
python -m venv venv
venv\Scripts\activate
```

Linux/Mac:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create .env file

```bash
cp .env.example .env
```

Then open `.env` and add your keys:

```env
OPENAI_API_KEY=your_openai_key_here
GROQ_API_KEY=your_groq_key_here
```

### 5. Run the app

```bash
python app.py
```

Open: http://127.0.0.1:7860

## HuggingFace Spaces Deployment

Add these as Secrets in your Space settings:
- `OPENAI_API_KEY`
- `GROQ_API_KEY`

## How To Use

1. Upload one or more files (TXT, PDF, CSV, DOCX)
2. Click **Process & Index Documents**
3. Ask a question in the Q&A section
4. Review the answer and source citations

## Get a Free Groq API Key

Visit: https://console.groq.com — free and very fast!

## License

Use freely as a learning resource or starting point for your own RAG projects.
