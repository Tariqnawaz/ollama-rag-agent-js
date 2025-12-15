# AI System Concepts & Diagrams - Beginner Guide

This document explains every concept with diagrams to help you understand how everything works together.

---

## Foundation Concepts

### 0.1 What is an LLM (Large Language Model)?

**Simple Explanation:**
An LLM is like a super-smart autocomplete. It's been trained on billions of words and learned patterns in language. When you give it a prompt, it predicts what words should come next.

**How it Works:**

```
┌─────────────────────────────────────────────────────────┐
│  Training Phase (Already done by Meta/OpenAI/etc)       │
│                                                          │
│  Billions of text documents                             │
│         ↓                                                │
│  Model learns patterns                                  │
│         ↓                                                │
│  Trained LLM (like llama3.2:3b)                        │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  Your Usage Phase                                        │
│                                                          │
│  Your prompt: "The capital of France is"                │
│         ↓                                                │
│  LLM processes (predicts next words)                    │
│         ↓                                                │
│  Response: "Paris"                                      │
└─────────────────────────────────────────────────────────┘
```

**Key Points:**
- LLM = Large Language Model
- Pre-trained (you don't train it, just use it)
- Stateless (no memory between calls)
- Predicts next words based on patterns

---

### 0.2 What is Ollama (LLM Runner)?

**Simple Explanation:**
Ollama is a tool that downloads, stores, and runs LLM models on your computer. Think of it like Docker for AI models.

**How it Works:**

```
┌──────────────────────────────────────────────────────────┐
│                    Your Computer                          │
│                                                           │
│  ┌─────────────────────────────────────────────────┐    │
│  │  Ollama (Running on port 11434)                 │    │
│  │                                                  │    │
│  │  ┌────────────────┐  ┌─────────────────┐       │    │
│  │  │ llama3.2:3b    │  │ nomic-embed-text│       │    │
│  │  │ (4.7 GB)       │  │ (274 MB)        │       │    │
│  │  └────────────────┘  └─────────────────┘       │    │
│  │                                                  │    │
│  │  API Endpoints:                                 │    │
│  │  • /api/generate    (text generation)          │    │
│  │  • /api/chat        (conversational)           │    │
│  │  • /api/embeddings  (text → vectors)           │    │
│  └─────────────────────────────────────────────────┘    │
│                         ↑                                │
│                         │                                │
│              Your Node.js App (fetch/axios)              │
└──────────────────────────────────────────────────────────┘
```

**Key Points:**
- Ollama = Local LLM server
- Manages models (download, update, run)
- Provides REST API (HTTP endpoints)
- No internet needed after download

---

### 0.3 Basic LLM Usage (Prompting)

**Simple Explanation:**
You send a prompt (question/instruction), LLM sends back a response. You can control behavior with system prompts and temperature.

**How it Works:**

```
┌─────────────────────────────────────────────────────────┐
│  Your Request to Ollama                                  │
│                                                          │
│  {                                                       │
│    model: "llama3.2:3b",                                │
│    messages: [                                           │
│      {                                                   │
│        role: "system",                                   │
│        content: "You are a helpful assistant"           │
│      },                    ← Sets LLM behavior          │
│      {                                                   │
│        role: "user",                                     │
│        content: "What is 2+2?"                          │
│      }                     ← Your actual question       │
│    ],                                                    │
│    temperature: 0.3        ← Creativity (0=focused,     │
│  }                                  1=creative)          │
│                                                          │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│  LLM Response                                            │
│                                                          │
│  {                                                       │
│    message: {                                            │
│      content: "2 + 2 equals 4"                          │
│    }                                                     │
│  }                                                       │
└─────────────────────────────────────────────────────────┘
```

**Temperature Effect:**
```
Temperature 0.0:  "2 + 2 equals 4"           (deterministic)
Temperature 0.5:  "2 + 2 is 4"               (slight variation)
Temperature 1.0:  "Two plus two makes four"  (more creative)
```

**Key Points:**
- System prompt = instructions for behavior
- User prompt = your question
- Temperature = creativity control
- Stateless = no memory of previous calls

---

## 1.0 What is RAG (Retrieval Augmented Generation)?

**Simple Explanation:**
RAG = Give the LLM relevant information before asking it a question. Without RAG, LLMs only know what they were trained on. With RAG, you give them YOUR documents to answer from.

**The Problem RAG Solves:**

```
WITHOUT RAG:
═══════════
User: "What's our company's vacation policy?"
LLM:  "I don't have access to your company's specific policies."
      ↑ LLM doesn't know your data!

WITH RAG:
════════
User: "What's our company's vacation policy?"
  ↓
System finds relevant docs: [employee_handbook.pdf - page 12]
  ↓
LLM: "According to your handbook, employees get 15 days vacation..."
     ↑ LLM answers from YOUR documents!
```

**How RAG Works (Simple):**

```
STEP 1: INDEXING (Do Once)
Your Documents → Break into chunks → Convert to vectors → Store

STEP 2: QUERY (Every Question)
User Question → Convert to vector → Find similar chunks → Give to LLM → Answer
```

**Key Points:**
- RAG = Retrieval (find docs) + Augmented (add to prompt) + Generation (LLM answers)
- LLM answers using YOUR data, not just training data
- Two phases: Indexing (setup) and Query (runtime)
- Vector embeddings enable semantic search

---

## RAG System - Complete Flow

### High-Level Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          RAG SYSTEM                                  │
│                                                                      │
│  INDEXING PHASE (Do once)                    QUERY PHASE (Every Q)  │
│  ════════════════════════                    ═══════════════════    │
│                                                                      │
│  Your Documents                              User Question          │
│       ↓                                            ↓                 │
│  1. CHUNKING                                  4. EMBED QUERY        │
│     Split into pieces                           (same as step 2)    │
│       ↓                                            ↓                 │
│  2. EMBEDDINGS                                5. RETRIEVAL          │
│     Convert to vectors                          Find similar chunks │
│       ↓                                            ↓                 │
│  3. STORAGE                                   6. GENERATION         │
│     Save as JSON                                LLM + Context       │
│                                                    ↓                 │
│                                               Answer with sources   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 1. Embeddings - Text to Numbers

### What is it?
Convert text into numerical vectors (arrays of numbers) that capture semantic meaning.

### How it Works:

```
INPUT TEXT                    EMBEDDING MODEL               OUTPUT VECTOR
═══════════                   ════════════════             ══════════════

"I love cats"                                              [0.234, -0.567,
      ↓                                                      0.123,  0.891,
      └──────────→  nomic-embed-text  ────────→             -0.445, 0.234,
                    (Ollama API)                             ...           ]
                                                            ↑
                                                       768 numbers total


"I love dogs"                                              [0.241, -0.552,
      ↓                                                      0.119,  0.876,
      └──────────→  nomic-embed-text  ────────→             -0.432, 0.228,
                    (Ollama API)                             ...           ]
                                                            ↑
                                                       Similar to "cats"!


"Python code"                                              [0.891,  0.234,
      ↓                                                     -0.776, -0.123,
      └──────────→  nomic-embed-text  ────────→              0.556, -0.334,
                    (Ollama API)                             ...           ]
                                                            ↑
                                                       Very different!
```

### Why it Matters:
- Makes text mathematically comparable
- Similar meanings = similar numbers
- Enables semantic search (search by meaning, not keywords)

### Implementation:
```javascript
async function embed(text) {
  const response = await fetch('http://localhost:11434/api/embeddings', {
    method: 'POST',
    body: JSON.stringify({
      model: 'nomic-embed-text',
      prompt: text
    })
  });
  const data = await response.json();
  return data.embedding; // Array of 768 numbers
}
```

---

## 2. Chunking - Split Documents

### What is it?
Breaking large documents into smaller pieces for better retrieval and processing.

### How it Works:

```
ORIGINAL DOCUMENT (Too big!)
═════════════════════════════════════════════════════════
Machine learning is a field of artificial intelligence
that uses statistical techniques to give computers the
ability to learn from data. Deep learning is a subset
of machine learning based on artificial neural networks.
Natural language processing enables computers to
understand human language...
[continues for 10,000 words]


        ↓  CHUNKING  ↓

CHUNK 1 (500 chars)                    CHUNK 2 (500 chars, 50 overlap)
═══════════════════                    ═══════════════════════════════
Machine learning is a field            to learn from data. Deep
of artificial intelligence             learning is a subset of
that uses statistical                  machine learning based on
techniques to give computers           artificial neural networks.
the ability to learn from data.        Natural language processing...
                  ↑                              ↑
                  └──────── OVERLAP ─────────────┘
                        (50 characters)
```

### Why We Need Overlap:

```
WITHOUT OVERLAP:                       WITH OVERLAP:
═══════════════                        ═════════════
Chunk 1: "...use machine"              Chunk 1: "...use machine learning"
Chunk 2: "learning for..."             Chunk 2: "...machine learning for..."
         ↑                                         ↑
    Concept split!                            Concept preserved!
```

### Why it Matters:
- LLMs have token limits (can't process entire books)
- Smaller chunks = more precise retrieval
- Better relevance (don't retrieve whole document for one sentence)

### Implementation:
```javascript
function chunkText(text, chunkSize = 500, overlap = 50) {
  const chunks = [];
  for (let i = 0; i < text.length; i += chunkSize - overlap) {
    chunks.push(text.slice(i, i + chunkSize));
  }
  return chunks;
}
```

---

## 3. Retrieval - Find Similar Chunks

### What is it?
Compare user question with stored chunks using cosine similarity to find most relevant pieces.

### How it Works - Cosine Similarity:

```
VECTOR SPACE (Simplified to 2D, actually 768D)
═════════════════════════════════════════════

     Vector 2
        ↑
        │    ╱
        │   ╱
        │  ╱ θ (small angle = similar!)
        │ ╱
        │╱________→ Vector 1
        O

Cosine Similarity = cos(θ)
• Small angle (similar) → score close to 1.0
• Large angle (different) → score close to 0.0
```

### Retrieval Process:

```
USER QUESTION                          KNOWLEDGE BASE
═════════════                          ══════════════

"What is machine                       Chunk 1: "Machine learning uses..."
 learning?"                            Embedding: [0.234, -0.567, ...]
     ↓
  EMBED                                Chunk 2: "Python is a language..."
     ↓                                 Embedding: [0.891, 0.234, ...]
[0.241, -0.552, ...]
     ↓                                 Chunk 3: "Deep learning is..."
     └──── CALCULATE SIMILARITY ────→  Embedding: [0.228, -0.541, ...]
                 ↓
           ┌─────────────────┐
           │  SIMILARITY     │
           │  SCORES:        │
           │                 │
           │  Chunk 1: 0.94  │ ← Most similar!
           │  Chunk 3: 0.87  │
           │  Chunk 2: 0.23  │
           └─────────────────┘
                 ↓
          Return Top-K (e.g., top 3)
```

### Why it Matters:
- Finds relevant info even with different wording
- "ML" will match "machine learning"
- Ranks by relevance

### Implementation:
```javascript
function cosineSimilarity(vecA, vecB) {
  const dotProduct = vecA.reduce((sum, a, i) => sum + a * vecB[i], 0);
  const magA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
  const magB = Math.sqrt(vecB.reduce((sum, b) => sum + b * b, 0));
  return dotProduct / (magA * magB);
}

async function retrieve(query, chunks, topK = 3) {
  const queryEmbed = await embed(query);
  const scores = chunks.map(chunk => ({
    chunk,
    score: cosineSimilarity(queryEmbed, chunk.embedding)
  }));
  scores.sort((a, b) => b.score - a.score);
  return scores.slice(0, topK);
}
```

---

## 4. Generation - LLM with Context

### What is it?
Feed retrieved chunks as context to LLM so it answers based on your documents, not general knowledge.

### How it Works:

```
RETRIEVED CHUNKS (from step 3)
═══════════════════════════════
Chunk 1: "Machine learning uses statistical techniques..."
Chunk 2: "Deep learning is a subset of machine learning..."
Chunk 3: "ML models learn from data without explicit programming..."

              ↓ FORMAT AS CONTEXT ↓

┌────────────────────────────────────────────────────────────┐
│  PROMPT TO LLM                                             │
│                                                            │
│  System: "You are a helpful assistant. Answer based       │
│           ONLY on the provided context. If the context    │
│           doesn't contain the answer, say so."            │
│                                                            │
│  Context:                                                  │
│  ---                                                       │
│  [Chunk 1 text]                                           │
│  [Chunk 2 text]                                           │
│  [Chunk 3 text]                                           │
│  ---                                                       │
│                                                            │
│  Question: "What is machine learning?"                    │
│                                                            │
│  Answer based only on the context above:                  │
└────────────────────────────────────────────────────────────┘
              ↓
┌────────────────────────────────────────────────────────────┐
│  LLM RESPONSE                                              │
│                                                            │
│  "Based on the context, machine learning is a field       │
│   that uses statistical techniques to enable computers    │
│   to learn from data without explicit programming.        │
│   Deep learning is a subset of machine learning."         │
│                                                            │
│  Sources: Chunk 1, Chunk 2, Chunk 3                       │
└────────────────────────────────────────────────────────────┘
```

### Why it Matters:
- Prevents hallucination (making things up)
- Answers based on YOUR documents
- Can cite sources
- Up-to-date info (your docs, not training data)

### Implementation:
```javascript
async function generateAnswer(question, retrievedChunks) {
  const context = retrievedChunks.map(c => c.text).join('\n\n');

  const response = await fetch('http://localhost:11434/api/chat', {
    method: 'POST',
    body: JSON.stringify({
      model: 'llama3.2:3b',
      messages: [
        {
          role: 'system',
          content: 'Answer based ONLY on provided context.'
        },
        {
          role: 'user',
          content: `Context:\n${context}\n\nQuestion: ${question}`
        }
      ]
    })
  });

  return await response.json();
}
```

---

## 5. Complete RAG Flow - Putting It All Together

### Full System Diagram:

```
┌═══════════════════════════════════════════════════════════════════════┐
│                        COMPLETE RAG SYSTEM                             │
└═══════════════════════════════════════════════════════════════════════┘

SETUP PHASE (Do Once)                    QUERY PHASE (Every Request)
═════════════════════                    ════════════════════════

┌──────────────────┐                     ┌──────────────────┐
│  Your Documents  │                     │  User Question   │
│  (PDF, TXT, etc) │                     │  "What is ML?"   │
└────────┬─────────┘                     └────────┬─────────┘
         │                                        │
         ↓                                        ↓
    ┌────────┐                              ┌──────────┐
    │ CHUNK  │                              │  EMBED   │
    └────┬───┘                              │  QUERY   │
         │                                  └─────┬────┘
         ↓                                        │
    [Chunk 1]                                     ↓
    [Chunk 2]                              [0.241, -0.552, ...]
    [Chunk 3]                                     │
         │                                        │
         ↓                                        ↓
    ┌────────┐                              ┌──────────────┐
    │ EMBED  │                              │  RETRIEVE    │
    │  ALL   │                              │  (Compare    │
    └────┬───┘                              │  similarity) │
         │                                  └──────┬───────┘
         ↓                                         │
    [Chunk 1 + embedding]                          ↓
    [Chunk 2 + embedding]                    [Most relevant
    [Chunk 3 + embedding]                     chunks]
         │                                         │
         ↓                                         ↓
    ┌────────┐                              ┌──────────────┐
    │ SAVE   │                              │  GENERATE    │
    │  JSON  │                              │  (LLM +      │
    └────────┘                              │   Context)   │
                                            └──────┬───────┘
                                                   │
                                                   ↓
                                            ┌──────────────┐
                                            │  Answer +    │
                                            │  Sources     │
                                            └──────────────┘
```

### Example End-to-End:

```
1. SETUP (Your documents)
   ═══════════════════════
   Document: "Machine learning guide.pdf"
      ↓ CHUNK
   → Chunk 1: "ML uses statistics..."
   → Chunk 2: "Deep learning is..."
   → Chunk 3: "Neural networks are..."
      ↓ EMBED EACH
   → Chunk 1: [0.234, -0.567, ...]
   → Chunk 2: [0.228, -0.541, ...]
   → Chunk 3: [0.156, -0.489, ...]
      ↓ SAVE
   → stored in data/embeddings/ml-guide.json

2. QUERY (User asks)
   ═════════════════
   Question: "What is deep learning?"
      ↓ EMBED
   → [0.221, -0.538, ...]
      ↓ RETRIEVE
   → Find similar chunks:
      • Chunk 2: 0.95 similarity ⭐
      • Chunk 1: 0.78 similarity
      • Chunk 3: 0.65 similarity
      ↓ TOP 2
   → Use Chunk 2 + Chunk 1 as context
      ↓ GENERATE
   → Prompt: "Context: [Chunk 2] [Chunk 1]\nQ: What is deep learning?"
      ↓ LLM
   → Answer: "Deep learning is a subset of machine learning
               that uses neural networks..."
      ↓ RETURN
   → { answer: "...", sources: ["Chunk 2", "Chunk 1"] }
```

---

## Data Storage Structure

### How We Store Processed Documents:

```
data/
└── embeddings/
    ├── doc1.json
    ├── doc2.json
    └── doc3.json

Each JSON file:
{
  "documentId": "uuid-1234",
  "filename": "ml-guide.pdf",
  "processedAt": "2025-12-13T20:00:00Z",
  "chunks": [
    {
      "chunkId": "chunk-1",
      "text": "Machine learning uses...",
      "embedding": [0.234, -0.567, 0.123, ...],  ← 768 numbers
      "position": 0
    },
    {
      "chunkId": "chunk-2",
      "text": "Deep learning is...",
      "embedding": [0.228, -0.541, 0.119, ...],
      "position": 1
    }
  ]
}
```

---

## API Structure (Simple)

### What We'll Build:

```
┌────────────────────────────────────────────────────────┐
│            Express Server (Port 3000)                   │
├────────────────────────────────────────────────────────┤
│                                                         │
│  POST /api/documents                                    │
│  ├─ Upload file                                        │
│  ├─ Chunk it                                           │
│  ├─ Embed chunks                                       │
│  └─ Save to data/embeddings/                           │
│                                                         │
│  POST /api/query                                        │
│  ├─ Receive question                                   │
│  ├─ Embed question                                     │
│  ├─ Retrieve similar chunks                            │
│  ├─ Generate answer with LLM                           │
│  └─ Return answer + sources                            │
│                                                         │
│  GET /api/health                                        │
│  └─ Check if system is running                         │
│                                                         │
└────────────────────────────────────────────────────────┘
```

---

## Summary: The Big Picture

```
┌─────────────────────────────────────────────────────────────────┐
│  YOU BUILD THIS:                                                │
│                                                                  │
│  1. Code to talk to Ollama (embeddings + generation)           │
│  2. Code to chunk documents                                     │
│  3. Code to calculate similarity                                │
│  4. Code to store/retrieve embeddings                           │
│  5. Express API to expose everything via HTTP                   │
│                                                                  │
│  RESULT:                                                         │
│  → Upload documents via API                                     │
│  → Ask questions                                                │
│  → Get answers based on YOUR documents                          │
│  → See which sources were used                                  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Next Steps

After understanding these diagrams, we'll build each component step-by-step:

1. ✅ **Foundation** - Test Ollama connection, basic prompts
2. ✅ **Embeddings** - Convert text to vectors
3. ✅ **Chunking** - Split documents
4. ✅ **Retrieval** - Find similar chunks
5. ✅ **Generation** - LLM answers with context
6. ✅ **API** - HTTP interface

**Time:** ~2 hours total
**Result:** Working RAG system you understand!

Ready to start building?
