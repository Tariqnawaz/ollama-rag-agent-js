# ollama-rag-agent-js

A Node.js starter kit for building local RAG (Retrieval-Augmented Generation) applications and AI agents with Ollama.

This project provides a local-first RAG and AI Agent framework for Node.js. It features a dual-source retrieval system (file-based and vector DB), multi-tool agent capabilities, and a finetuning data preparation pipeline, all powered by Ollama.

## Key Features

- **Dual-Source RAG API**: Query your documents using either a fast, local LanceDB vector database or simple JSON files.
- **Multi-Tool AI Agent**: An intelligent agent that can reason and use tools to answer questions, including a RAG search tool and a calculator.
- **Powered by Ollama**: Runs entirely on your local machine using any compatible model from Ollama.
- **Finetuning Ready**: Includes a Python script to automatically generate a question-answer dataset from your documents, preparing you for model finetuning.
- **Modular & Extendable**: Cleanly structured services for each part of the RAG pipeline, making it easy to understand and extend.

## Architecture Overview

```
+----------------+      +---------------------+      +-----------------+
|   User / API   |----->|  Node.js / Express  |----->|     Ollama      |
+----------------+      |       Server        |      | (LLM Runner)    |
                        +---------------------+      +-----------------+
                                |         ^
                      +---------+---------+
                      |                   |
            +---------v---------+    +----v----------------+
            |  RAG API (/ask)   |    | Agent API (/chat)   |
            +-------------------+    +---------------------+
                      |                   |
            +---------v---------+    +----v----------------+
            | Retrieval Service |    |  Agent Reasoning    |
            +-------------------+    |        Loop         |
                      |              +---------------------+
            +---------+---------+         |           |
            |                   |    +----v-----+ +---v--------+
+-----------v-----------+ +-----v------+ | RAG Tool | | Calculator |
| LanceDB Vector Store  | | JSON File  | +----------+ +------------+
+-----------------------+ |  Storage   |
                          +------------+
```

## Prerequisites

- [Node.js](https://nodejs.org/en) (v18 or newer recommended)
- [Ollama](https://ollama.com/) installed and running.
- An Ollama model pulled. This project is tested with `llama3.2:3b`.
  ```bash
  ollama pull llama3.2:3b
  ollama pull nomic-embed-text
  ```
- (For finetuning) [Python](https://www.python.org/) installed.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Tariqnawaz/ollama-rag-agent-js.git
    cd ollama-rag-agent-js
    ```

2.  **Install Node.js dependencies:**
    ```bash
    npm install
    ```

3.  **Place your documents:**
    Add any `.pdf` or `.txt` files you want to query into the `data/documents/raw/` directory. A sample `rag.pdf` is already included.


## Usage

### 1. Index Your Documents

Before you can query your documents, you need to process and store them.

**To store in a local JSON file:**
Run the `test-storage.js` script. This reads your raw documents, chunks them, generates embeddings, and saves them to `data/embeddings/`.
```bash
node test/test-storage.js
```

**To store in the LanceDB vector database:**
Run the `test-vectordb.js` script. This will populate the local LanceDB database with a small subset of your document for quick testing.
```bash
node test/test-vectordb.js
```

### 2. Run the Server

Start the API and agent server:
```bash
npm start
```
The server will run on `http://localhost:3000`.

### 3. Query the API

#### RAG Query (`/api/ask`)

You can query your documents by specifying a `source` (`"file"` or `"db"`).

**Query from the file:**
```bash
curl -X POST http://localhost:3000/api/ask \
     -H "Content-Type: application/json" \
     -d "{\"question\":\"What is machine learning?\",\"filename\":\"rag.pdf\",\"source\":\"file\"}"
```

**Query from the database:**
```bash
curl -X POST http://localhost:3000/api/ask \
     -H "Content-Type: application/json" \
     -d "{\"question\":\"What is machine learning?\",\"filename\":\"rag.pdf\",\"source\":\"db\"}"
```

#### Agent Chat (`/api/agent/chat`)

Chat with the AI agent. The agent will decide which tool to use based on the `source` parameter.

**Chat using the database RAG tool:**
```bash
curl -X POST http://localhost:3000/api/agent/chat \
     -H "Content-Type: application/json" \
     -d "{\"message\":\"What is RAG?\",\"filename\":\"rag.pdf\",\"source\":\"db\"}"
```

**Chat using the file-based RAG tool:**
```bash
curl -X POST http://localhost:3000/api/agent/chat \
     -H "Content-Type: application/json" \
     -d "{\"message\":\"What is RAG?\",\"filename\":\"rag.pdf\",\"source\":\"file\"}"
```

## Finetuning Data Preparation

This project includes a Python script to generate a training dataset from your documents in the required JSONL format for model finetuning.

1.  **Install Python dependencies:**
    ```bash
    pip install -r python/requirements.txt
    ```

2.  **Run the script:**
    ```bash
    python python/prepare_training_data.py
    ```
    This will create a `training_data.jsonl` file in the `python/` directory, ready to be used with finetuning frameworks.
