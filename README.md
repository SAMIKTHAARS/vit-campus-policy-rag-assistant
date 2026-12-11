# Campus Assistant — Two-Tier Campus Policies RAG System

A full-stack **Retrieval-Augmented Generation (RAG)** web application built to help VIT students query academic regulations, student codes of conduct, and day-to-day campus practices through a conversational interface with cited sources.

---

## Table of Contents

- [Overview & Key Features](#overview--key-features)
- [System Architecture](#system-architecture)
- [How the Two-Tier RAG Pipeline Works](#how-the-two-tier-rag-pipeline-works)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Step-by-Step Setup & Installation](#step-by-step-setup--installation)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Backend (Python FastAPI + ChromaDB)](#2-backend-python-fastapi--chromadb)
  - [3. Ingest Documents into ChromaDB](#3-ingest-documents-into-chromadb)
  - [4. API Gateway (Node.js + Express)](#4-api-gateway-nodejs--express)
  - [5. Frontend (React + Vite + Tailwind CSS)](#5-frontend-react--vite--tailwind-css)
- [Running the Full Application](#running-the-full-application)
- [Verification & Diagnostic Scripts](#verification--diagnostic-scripts)
- [API Reference](#api-reference)
- [Configuration & Updating the Knowledge Base](#configuration--updating-the-knowledge-base)
- [Production Considerations](#production-considerations)

---

## Overview & Key Features

Students often face a gap between **written campus policy** and **how things work in practice**. This project bridges that gap with a **two-tier RAG pipeline**:

- **Two-Tier Retrieval (`official` vs. `informal`)**: Separately retrieves chunks from official policy PDFs and curated student-reported notes (`informal.csv`), preventing small numbers of practical notes from getting buried under large official documents.
- **Distance-Filtered Informal Results**: Uses a configurable L2 distance cutoff (`INFORMAL_SCORE_THRESHOLD`) on student-reported entries so unrelated informal notes are excluded rather than forced into answers.
- **Clear Source Separation & Citations**: The LLM is instructed to keep official regulations clearly separated from unverified student-reported notes, and the UI displays expandable `§ Sources` citations with document names, page numbers, and `Student-reported` badges.
- **Conversational Follow-Ups**: Follow-up questions (e.g., *"What happens if a student doesn't meet that requirement?"*) are rewritten into standalone queries using recent conversation turns before vector search, while conversation history is managed server-side by the API gateway.

---

## System Architecture

The application uses a three-service architecture:

```text
┌────────────────────────────┐
│   React + Vite Frontend    │   http://localhost:5173
│  (frontend/src/App.tsx)    │
└─────────────┬──────────────┘
              │ HTTP (POST /api/session, POST /api/ask)
              ▼
┌────────────────────────────┐
│  Node.js + Express Gateway │   http://127.0.0.1:4000
│    (gateway/server.js)     │   • Manages in-memory session history
└─────────────┬──────────────┘
              │ HTTP (POST /ask, GET /health)
              ▼
┌────────────────────────────┐
│ Python FastAPI NLP Service │   http://127.0.0.1:8000
│     (backend/main.py)      │
└──────┬──────────────┬──────┘
       │              │
       ▼              ▼
┌─────────────┐ ┌─────────────────────────┐
│  ChromaDB   │ │      Groq LLM API       │
│ ./chroma_db │ │  (openai/gpt-oss-20b)   │
└─────────────┘ └─────────────────────────┘
```

1. **Frontend (`frontend/`)**: Provides the chat interface, renders Markdown responses, and shows collapsible source citations.
2. **API Gateway (`gateway/`)**: Creates UUID-based sessions, stores per-session conversation history in memory, and forwards questions + history to FastAPI.
3. **NLP Microservice (`backend/`)**: Condenses follow-up questions, runs tiered semantic search against ChromaDB using HuggingFace embeddings, and generates grounded answers via Groq.

---

## How the Two-Tier RAG Pipeline Works

### 1. Ingestion (`backend/ingest.py`)
- **Official Tier (`tier: "official"`)**: Loads all `.pdf` and `.txt` files from `backend/data/` using `PyPDFLoader` and `TextLoader`, tags them with `tier="official"`, and splits them into `500`-character chunks with `50`-character overlap via `RecursiveCharacterTextSplitter`.
- **Informal Tier (`tier: "informal"`)**: Reads `backend/data/informal/informal.csv`, keeps rows where `ready` is `yes`, formats each row into one self-contained `Document` (without splitting), and tags it with `tier="informal"`.
- **Vector Store Rebuild**: Clears `./chroma_db` and embeds all chunks with `sentence-transformers/all-MiniLM-L6-v2` into the `campus_policies` ChromaDB collection.

### 2. Query & Generation (`backend/main.py`)
1. **Query Condensing (`condense_question`)**: If prior conversation history exists, the last 4 turns are used to rewrite the latest question into a standalone query before embedding.
2. **Tiered Retrieval (`retrieve_tiered`)**:
   - Fetches top `K_OFFICIAL` (`3`) chunks where `tier == "official"`.
   - Fetches top `K_INFORMAL` (`2`) chunks where `tier == "informal"`, then drops any chunk whose Chroma L2 distance exceeds `INFORMAL_SCORE_THRESHOLD` (`1.1`).
3. **Grounded Answer Generation (`generate_answer`)**: Sends the retrieved official chunks, optional student-reported chunks, conversation history, and `SYSTEM_PROMPT` to Groq (`openai/gpt-oss-20b`, `temperature=0.2`, `reasoning_effort="low"`).

---

## Project Structure

```text
campus-rag-assistant-main/
├── .gitignore
├── README.md
├── backend/
│   ├── data/
│   │   ├── Codeofconduct.pdf
│   │   ├── FFCS Academic Regulations 5.0.pdf
│   │   ├── Student-Code-of-Conduct.pdf
│   │   └── informal/
│   │       └── informal.csv          # Curated student-reported campus notes
│   ├── ingest.py                     # Document chunking & ChromaDB ingestion pipeline
│   ├── main.py                       # FastAPI NLP service (/health, /ask)
│   ├── query.py                      # CLI retriever sanity-check tool
│   ├── test_api.py                   # Manual FastAPI endpoint & follow-up test
│   ├── list_groq_models.py           # Lists models available for your GROQ_API_KEY
│   └── requirements.txt              # Base Python dependencies
├── gateway/
│   ├── package.json
│   ├── package-lock.json
│   ├── server.js                     # Express API gateway & in-memory session store
│   └── test_gateway.js               # End-to-end gateway session & follow-up test
└── frontend/
    ├── .env.example                  # Example VITE_GATEWAY_URL config
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── postcss.config.js
    ├── tailwind.config.js
    ├── tsconfig.json
    ├── tsconfig.node.json
    ├── vite.config.ts                # Vite dev server (port 5173)
    └── src/
        ├── App.tsx                   # Main chat view & session lifecycle
        ├── api.ts                    # Gateway API client
        ├── types.ts                  # TypeScript interfaces (Source, AskResponse, ChatEntry)
        ├── main.tsx
        ├── index.css
        └── components/
            ├── Header.tsx
            ├── ChatEntry.tsx         # Question, Markdown answer & expandable § Sources
            └── Composer.tsx          # Input bar (Enter to send, Shift+Enter for newline)
```

---

## Tech Stack

- **Backend / AI**: Python, FastAPI, Uvicorn, LangChain (`langchain-chroma`, `langchain-huggingface`, `langchain-community`), ChromaDB, Sentence-Transformers (`all-MiniLM-L6-v2`), PyPDF, Groq SDK (`openai/gpt-oss-20b`)
- **API Gateway**: Node.js (18+), Express 4, CORS, `dotenv`
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, `react-markdown`

---

## Prerequisites

Make sure the following are installed on your machine:

- **Python 3.10+** and `pip`
- **Node.js >= 18.0.0** and `npm` (Node 18+ is required by `gateway/server.js` for built-in `fetch` and `crypto.randomUUID`)
- **Groq API Key** — free key available from [https://console.groq.com](https://console.groq.com)

---

## Step-by-Step Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/SAMIKTHAARS/vit-campus-policy-rag-assistant.git
cd vit-campus-policy-rag-assistant
```

### 2. Backend (Python FastAPI + ChromaDB)

Navigate to `backend/`, create a virtual environment, and install the required packages:

```bash
cd backend
python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt)**:
  ```cmd
  venv\Scripts\activate.bat
  ```
- **macOS / Linux**:
  ```bash
  source venv/bin/activate
  ```

Install Python dependencies (including `python-dotenv`, `groq`, `langchain-chroma`, and `requests` used by `main.py`, `test_api.py`, and `list_groq_models.py`):

```bash
pip install -r requirements.txt
pip install python-dotenv langchain-chroma requests
pip install -U groq
```

Create a `.env` file inside `backend/`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

*(Optional)* Verify which models your Groq API key can access:

```bash
python list_groq_models.py
```

### 3. Ingest Documents into ChromaDB

From `backend/` (with your virtual environment activated), build the local vector store (`./chroma_db`):

```bash
python ingest.py
```

> **Note:** The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` model from HuggingFace. Whenever you re-run `ingest.py` later, stop the `uvicorn` server first so ChromaDB is not locked, then restart `uvicorn` afterwards.

### 4. API Gateway (Node.js + Express)

Open a new terminal, navigate to `gateway/`, and install dependencies:

```bash
cd gateway
npm install
```

*(Optional)* Create `gateway/.env` if you want to override the default port or FastAPI URL:

```env
PORT=4000
FASTAPI_URL=http://127.0.0.1:8000
```

### 5. Frontend (React + Vite + Tailwind CSS)

Open another terminal, navigate to `frontend/`, install dependencies, and create `.env` from `.env.example`:

```bash
cd frontend
npm install
```

Create `frontend/.env`:

- **Windows (PowerShell)**:
  ```powershell
  Copy-Item .env.example .env
  ```
- **macOS / Linux**:
  ```bash
  cp .env.example .env
  ```

`frontend/.env` defaults to:

```env
VITE_GATEWAY_URL=http://127.0.0.1:4000
```

---

## Running the Full Application

Start all three services in **three separate terminals** (order: Backend → Gateway → Frontend):

1. **Terminal 1 — FastAPI Backend** (from `backend/` with `venv` activated):
   ```bash
   uvicorn main:app --reload
   ```
   Runs at `http://127.0.0.1:8000`.

2. **Terminal 2 — Express Gateway** (from `gateway/`):
   ```bash
   npm start
   ```
   *(Or `npm run dev` for auto-reload on Node 18.11+.)*
   Runs at `http://127.0.0.1:4000`.

3. **Terminal 3 — React Frontend** (from `frontend/`):
   ```bash
   npm run dev
   ```
   Runs at `http://localhost:5173`. Open that URL in your browser to use the app.

---

## Verification & Diagnostic Scripts

- **Test vector retrieval directly** (no LLM call, from `backend/`):
  ```bash
  python query.py "What is the policy on medical leave?"
  # Or run interactively:
  python query.py
  ```
- **Test the FastAPI backend + follow-up rewriting** (with `uvicorn` running, from `backend/`):
  ```bash
  python test_api.py
  ```
- **Test the Gateway + Session History end-to-end** (with both `uvicorn` and `gateway` running, from `gateway/`):
  ```bash
  node test_gateway.js
  ```

---

## API Reference

### FastAPI NLP Service (`http://127.0.0.1:8000`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns `{"status": "ok", "chunks_indexed": <count>}` |
| `POST` | `/ask` | Accepts `{"question": "...", "history": [...]}` and returns `{"answer": "...", "sources": [...]}` |

### Express API Gateway (`http://127.0.0.1:4000`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Checks gateway health and proxies `/health` from the FastAPI service |
| `POST` | `/api/session` | Creates a new conversation session and returns `{"sessionId": "..."}` |
| `POST` | `/api/ask` | Accepts `{"sessionId": "...", "question": "..."}`, attaches stored history, calls FastAPI, updates history, and returns `{"sessionId", "answer", "sources"}` |
| `DELETE` | `/api/session/:sessionId` | Deletes a session's stored conversation history |

---

## Configuration & Updating the Knowledge Base

- **Adding Official Documents**: Place `.pdf` or `.txt` files inside `backend/data/` and re-run `python ingest.py`.
- **Adding Informal Student Notes**: Add rows to `backend/data/informal/informal.csv` with `ready` set to `yes` (columns: `ready`, `topic`, `student_question`, `official_rule`, `reality`, `applies_to`, `source_type`, `confirmed_by`, `last_verified`, `keywords`), then re-run `python ingest.py`.
- **Tuning Retrieval & Model Settings** (in `backend/main.py`):
  - `K_OFFICIAL` (`3`) / `K_INFORMAL` (`2`): Number of candidate chunks fetched per tier.
  - `INFORMAL_SCORE_THRESHOLD` (`1.1`): Max L2 distance for informal hits; inspect the `informal distances:` terminal logs while testing queries to calibrate.
  - `GROQ_MODEL` (`openai/gpt-oss-20b`), `REASONING_EFFORT` (`"low"`), `ANSWER_MAX_TOKENS` (`2000`), `REWRITE_MAX_TOKENS` (`400`).

---

## Production Considerations

Before deploying to a public environment:
1. Restrict CORS origins in `backend/main.py` (`allow_origins=[...]`) and `gateway/server.js` (`cors({ origin: "..." })`).
2. Replace the in-memory `sessions` `Map` in `gateway/server.js` with Redis or a persistent database if running multiple instances or requiring persistence across restarts.
3. Build the frontend bundle with `npm run build` in `frontend/` and serve the static output in `frontend/dist/`.
