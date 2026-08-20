# DevInsight: Autonomous Technical Research & RAG Agent

**DevInsight** is an autonomous CLI-based Python engineering research assistant powered by LangChain, LangGraph, and ChromaDB. It processes complex developer inquiries by dynamically choosing whether to:
1. Perform vector similarity search over internal repository documentation (**Internal RAG Tool**).
2. Execute live Python code snippets in a sandboxed execution tool to test logic or compute mathematical results (**Python Executor Tool**).
3. Search the live web for up-to-date documentation, syntax standards, or error resolutions (**Web Search Tool**).

---

## Directory Structure

```text
devinsight/
│
├── data/
│   └── docs/             # Target directory for PDF, TXT, and MD files for RAG ingestion
├── chroma_db/            # Local directory for persisted ChromaDB vector embeddings
│
├── src/
│   ├── __init__.py
│   ├── config.py         # Environment variables, API keys, paths, and default parameters
│   ├── vectorstore.py    # Document ingestion, text chunking, embedding, and retriever setup
│   ├── tools.py          # Custom tool definitions (Internal RAG, Python REPL, Web Search)
│   ├── agent.py          # ReAct agent loop, prompt strategy, and execution logging
│   └── main.py           # CLI entry point with interactive REPL loop
│
├── tests/
│   └── test_devinsight.py # Automated test suite for components and tools
│
├── requirements.txt      # Dependency specification file
├── .env.example          # Environment variables template
├── .env                  # Environment variables file (local keys)
└── README.md             # Project documentation and usage guide
```

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.10+** installed.
- An API Key for **OpenAI** (`OPENAI_API_KEY`) or **Google Gemini** (`GEMINI_API_KEY` / `GOOGLE_API_KEY`).

### 2. Install Dependencies
Create a virtual environment (optional but recommended) and install required dependencies:

```bash
# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy the `.env.example` file to `.env` and set your API keys:

```bash
cp .env.example .env
```

Open `.env` and add your key:
```env
OPENAI_API_KEY=your_openai_api_key_here
# OR
GEMINI_API_KEY=your_gemini_api_key_here

MODEL_NAME=gpt-4o-mini
DOCS_DIR=./data/docs
CHROMA_DB_DIR=./chroma_db
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

---

## Usage Guide

### Running the Agent
Run the main CLI script:

```bash
python src/main.py
```

Upon launching:
1. DevInsight automatically verifies if `./chroma_db` exists and is populated. If empty, it automatically ingests documents from `./data/docs/` (including `data/docs/sample_tech_doc.txt`).
2. An interactive terminal REPL starts up where you can type queries.

### Example Queries

- **Internal RAG Query:**
  ```text
  [DevInsight] > What is the text chunk size specified in the DevInsight technical documentation?
  ```
- **Python Code Verification Query:**
  ```text
  [DevInsight] > Calculate the 15th Fibonacci number using Python and print the result.
  ```
- **Web Search Query:**
  ```text
  [DevInsight] > What are the latest features added in Python 3.12?
  ```
- **Re-ingest Updated Documents:**
  ```text
  [DevInsight] > reingest
  ```
- **Exit CLI:**
  ```text
  [DevInsight] > q
  ```

---

## Running Unit & Integration Tests

Run the test suite to verify configuration, document ingestion, tool functionality, and agent orchestration:

```bash
python -m unittest discover tests
```
