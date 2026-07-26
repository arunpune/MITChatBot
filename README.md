# AcademiQ

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Node.js](https://img.shields.io/badge/Node.js-18%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)](https://ollama.com/)
[![pgvector](https://img.shields.io/badge/pgvector-0.5%2B-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Your privacy-first AI academic advisor — runs entirely on your machine.**

AcademiQ is a locally-running AI-powered academic chatbot for students. It uses a **RAG (Retrieval-Augmented Generation)** pipeline to answer questions grounded in your institution's actual documents — policies, syllabi, faculty directories, and more — with zero data leaving your machine.

Students can ask about study strategies, exam preparation, career planning, academic writing, and stress management. Answers cite real institutional documents retrieved in real time from a local vector database.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Key Concepts](#key-concepts)
3. [File Structure](#file-structure)
4. [Prerequisites](#prerequisites)
5. [Quickstart — Python Server (Primary)](#quickstart--python-server-primary)
6. [Alternative — Node.js Server](#alternative--nodejs-server)
7. [API Reference](#api-reference)
8. [Knowledge Base](#knowledge-base)
9. [Configuration Reference](#configuration-reference)
10. [RAG Inspector](#rag-inspector)
11. [Contributing & Extending](#contributing--extending)
12. [Tech Stack](#tech-stack)

---

## Architecture

AcademiQ ships with two backend options. The **Python server** is the primary, full-featured option with a local RAG pipeline. The **Node.js server** is a lightweight proxy to Anthropic Claude with no RAG.

### RAG Pipeline Flow (Python Server)

```mermaid
flowchart TD
    A([Student types a query]) --> B[chat.js sends POST /api/chat]
    B --> C{server.py}
    C --> D[Embed query via Ollama\nnomic-embed-text → 768-dim vector]
    D --> E[Cosine similarity search\nin pgvector IVFFlat index]
    E --> F{Similarity ≥ 0.3?}
    F -- Yes --> G[Retrieve Top-K chunks\nfrom document_chunks table]
    F -- No --> H[No RAG context used]
    G --> I[Inject chunks into\ntopic-specific System Prompt]
    H --> I
    I --> J[Call Ollama LLM\nllama3.2:3b]
    J --> K[Return reply + source names + chunk details]
    K --> L([Student sees answer\nwith citation pills])
```

### System Overview

```
┌──────────────────────────────────────────────────────────────┐
│                       Browser (Frontend)                     │
│   index.html · css/style.css · js/chat.js                   │
│   6 Topic Modes · RAG Inspector · KB Manager · Theme Toggle  │
└───────────────────────┬──────────────────────────────────────┘
                        │ HTTP REST on port 3000
         ┌──────────────┴──────────────┐
         │                             │
 ┌───────▼────────┐           ┌────────▼────────┐
 │   server.py    │           │   server.js      │
 │  (Python)      │           │  (Node.js proxy) │
 │  PRIMARY ✓     │           │  ALTERNATIVE     │
 └───┬────────┬───┘           └────────┬─────────┘
     │        │                        │
 ┌───▼──┐ ┌──▼──────────┐    ┌────────▼──────────┐
 │Ollama│ │ PostgreSQL + │    │   Anthropic API   │
 │Local │ │  pgvector    │    │  claude-3-* (paid)│
 │ LLM  │ │  (Docker)    │    └───────────────────┘
 └──────┘ └─────────────┘
```

---

## Key Concepts

This section explains the AI/ML techniques powering AcademiQ. If you are new to RAG or vector databases, read this before diving into the code.

---

### 1. RAG — Retrieval-Augmented Generation

Large Language Models are trained on general data and know nothing about your institution's specific policies. **RAG** fixes this by retrieving relevant passages from a local document store at query time and injecting them into the prompt *before* calling the LLM.

**Why it matters:**
- Answers are grounded in real documents, not hallucinated.
- You control the knowledge base — update it anytime by uploading new files.
- Works with any LLM; no fine-tuning or model retraining required.

**How it works step by step:**

```
1. Student sends a message
2. The message is converted to a 768-dim embedding vector
3. That vector is compared against all stored document embeddings using cosine similarity
4. The top-3 most relevant chunks (score ≥ 0.3) are retrieved from PostgreSQL
5. Those chunks are prepended to the system prompt
6. The LLM generates a response using the injected context
7. The response is returned with source citations
```

---

### 2. Embeddings

An **embedding** is a list of floating-point numbers (a vector) that represents the *semantic meaning* of a piece of text. Two sentences with similar meaning will have vectors that point in nearly the same direction — even if they use completely different words.

**Example:**
- "How do I avoid plagiarism?" and "What counts as academic dishonesty?" would produce very similar vectors, causing the correct policy document to be retrieved for either question.

AcademiQ uses the `nomic-embed-text` model (served locally by Ollama) to produce **768-dimensional** vectors for every document chunk stored in the database, and for every incoming user message at query time.

---

### 3. Ollama — Local LLM Runtime

[Ollama](https://ollama.com) runs open-source LLMs directly on your machine. No API key, no cloud services, no usage fees, and no data leaves your machine.

AcademiQ uses two Ollama models:

| Role | Model | Size | Notes |
|---|---|---|---|
| Chat generation | `llama3.2:3b` | ~2 GB | Meta's 3-billion parameter model. Fast on consumer hardware. |
| Text embedding | `nomic-embed-text` | ~274 MB | Produces 768-dimensional sentence embeddings. |

Ollama exposes a local REST API at `http://localhost:11434`. The Python server calls:
- `POST /api/embeddings` — to embed text chunks and user queries
- `POST /api/chat` — to generate conversational replies

---

### 4. pgvector — Vector Database in PostgreSQL

[pgvector](https://github.com/pgvector/pgvector) is a PostgreSQL extension that adds a native `VECTOR` column type and distance operators. AcademiQ stores all document embeddings in a `document_chunks` table inside a Dockerized PostgreSQL instance.

**Database schema:**

```sql
CREATE TABLE document_chunks (
    id        SERIAL PRIMARY KEY,
    source    TEXT NOT NULL,      -- original filename (e.g. "grading_policy.txt")
    file_type TEXT NOT NULL,      -- file extension without dot (e.g. "txt", "pdf")
    content   TEXT NOT NULL,      -- the text chunk itself
    embedding VECTOR(768)         -- nomic-embed-text output
);
```

**Distance operators:**
| Operator | Distance type | Use case |
|---|---|---|
| `<=>` | Cosine distance | Used here — angle between vectors |
| `<->` | Euclidean (L2) distance | Geometric distance |
| `<#>` | Negative inner product | Dot product similarity |

**Index type — IVFFlat:**  
The `IVFFlat` (Inverted File Flat) index partitions the vector space into Voronoi cells called "lists". At query time only the nearest lists are scanned, making search much faster than a full table scan.

```sql
CREATE INDEX document_chunks_embedding_idx
ON document_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 10);
```

---

### 5. Text Chunking

A large document cannot fit inside a single embedding or a single prompt context window. AcademiQ splits every document into **overlapping character-based chunks**:

| Parameter | Value | Purpose |
|---|---|---|
| `CHUNK_SIZE` | 500 chars | Maximum size of each chunk |
| `CHUNK_OVERLAP` | 80 chars | Overlap between consecutive chunks — prevents losing context at boundaries |
| Min chunk length | 40 chars | Tiny fragments are discarded |
| Boundary preference | `\n\n` → `. ` → `\n` → ` ` | Splits at natural language boundaries when possible |

Overlap ensures that a sentence split across two chunks can still be matched by either chunk during retrieval.

---

### 6. Cosine Similarity & Relevance Threshold

Cosine similarity measures the angle between two embedding vectors, producing a score from 0 to 1:
- `1.0` — identical semantic meaning
- `0.5` — loosely related
- `0.0` — completely unrelated

$$\text{similarity} = 1 - \text{cosine\_distance} = 1 - \frac{\vec{A} \cdot \vec{B}}{|\vec{A}||\vec{B}|}$$

AcademiQ retrieves only chunks with similarity **≥ 0.3** to prevent irrelevant content from polluting the prompt. Up to **3 chunks** (`TOP_K = 3`) are injected per query.

---

### 7. Topic-Based System Prompts

AcademiQ defines six advisor personas in `SYSTEM_PROMPTS` (in `server.py`). The active topic's system prompt is sent to the LLM on every turn:

| Topic key | Persona focus |
|---|---|
| `general` | Broad academic guidance — study, majors, writing, wellbeing |
| `study` | Study schedules, Pomodoro technique, spaced repetition, active recall |
| `exams` | Exam revision plans, test-taking strategies, managing anxiety |
| `career` | Major selection, career pathways, internships, graduate school |
| `writing` | Essay structure, thesis statements, APA / MLA / Chicago citations |
| `stress` | Burnout prevention, work-life balance, motivation, mental health |

When RAG chunks are found, they are appended to the system prompt with instructions to cite sources naturally, without mentioning that context was provided.

---

### 8. Multi-Turn Conversation History

The full `conversationHistory` array from `chat.js` is sent to the LLM on every request. This lets the LLM remember what was said earlier in the same session. History is reset when the user clicks **New Session**.

---

### 9. Live Document Upload

Users can upload new documents directly from the web UI without restarting the server. The flow is:

```
1. User selects or drops a file in the Knowledge Base modal
2. chat.js reads the file as a base64 data URI
3. POST /api/upload sends { filename, data } to server.py
4. server.py decodes the bytes, saves to knowledge_base/, extracts text,
   chunks it, embeds every chunk via Ollama, and inserts into pgvector
5. If the filename already exists, old chunks are deleted first (safe re-upload)
6. The document is immediately searchable
```

Supported formats: `.txt`, `.md`, `.html`, `.htm`, `.pdf`

---

### 10. Frontend Architecture (chat.js)

The entire frontend is a single vanilla-JS file with no framework dependency:

| Feature | How it works |
|---|---|
| **Topic switching** | Updates `currentTopic` variable; label shown in header |
| **Message rendering** | `appendMessage()` creates DOM nodes, runs `formatMarkdown()` for assistant replies |
| **Markdown formatting** | Custom `formatMarkdown()` handles fenced code blocks, headings, ordered/unordered lists, bold, italic, inline code |
| **Typing indicator** | Animated 3-dot CSS bubble shown while awaiting LLM response |
| **RAG Inspector** | Citation pills trigger `openRagInspector()`, which shows retrieved chunks + cosine scores |
| **KB modal** | `fetchDocuments()` polls `/api/documents`; shows doc cards with chunk counts and delete buttons |
| **File upload** | FileReader API → base64 → `POST /api/upload`; progress shown in upload banner |
| **Dropzone** | Drag-and-drop events on the upload area trigger the same upload pipeline |
| **Status polling** | `updateStatusBadge()` calls `/api/status` every 20 seconds to show Ollama/DB health |
| **Theme** | `data-theme` attribute on `<html>`; CSS custom properties switch the full palette; persisted in `localStorage` |
| **Mobile sidebar** | CSS class toggling + overlay; sidebar closes on topic select or overlay click |

---

## File Structure

```
academiq/
├── index.html            # Single-page frontend (chat UI, KB modal, RAG inspector modal)
├── css/
│   └── style.css         # Full design system — dark/light CSS custom properties,
│                         #   responsive layout, message bubbles, modals, animations
├── js/
│   └── chat.js           # All client-side logic — topics, conversation history,
│                         #   RAG inspector, KB manager, markdown formatter, theme,
│                         #   file upload with drag-and-drop, status polling
│
├── server.py             # ★ PRIMARY backend (Python 3.9+)
│                         #   HTTP server, full RAG pipeline, all REST endpoints,
│                         #   Ollama chat + embedding calls, pgvector queries,
│                         #   live file upload/ingest, document delete
│
├── server.js             # ALTERNATIVE backend (Node.js 18+)
│                         #   Simple proxy: /api/chat → Anthropic Claude API
│                         #   No RAG, no vector DB, requires ANTHROPIC_API_KEY
│
├── setup_db.py           # One-time (re-runnable) ingestion script
│                         #   Checks Ollama → connects PostgreSQL → creates schema
│                         #   + IVFFlat index → reads knowledge_base/ → chunks,
│                         #   embeds, and inserts every document
│
├── requirements.txt      # Python dependencies
│
└── knowledge_base/       # Source documents — add your own files here
    ├── academic_integrity.txt    # Plagiarism policy and penalty tiers
    ├── faculty_hours.txt         # Faculty office hours directory
    ├── grading_policy.txt        # GPA rules, probation, Dean's List
    └── registration_faq.txt      # Registration windows, add/drop, credit limits
```

---

## Prerequisites

### Python Server (Primary)

| Requirement | Version | Check |
|---|---|---|
| Python | 3.9+ | `python --version` |
| [Ollama](https://ollama.com/download) | Latest | Must be running before server start |
| Docker | 20+ | `docker --version` |

### Node.js Server (Alternative — no Docker needed)

| Requirement | Version | Check |
|---|---|---|
| Node.js | 18+ | `node --version` |
| Anthropic API Key | — | [console.anthropic.com](https://console.anthropic.com/) |

---

## Quickstart — Python Server (Primary)


### Step 1 — Start the pgvector Database Container

Run Dockers on your machine
Make sure Dockers is running

```bash
docker run -d \
  --name academiq-db \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=academiq \
  -p 5433:5432 \
  pgvector/pgvector:pg15
```

> Port `5433` on your host maps to `5432` inside the container. This avoids conflicts with any locally-installed PostgreSQL. Verify with: `docker ps | grep academiq-db`

**Windows (PowerShell):**
```powershell
docker run -d --name academiq-db `
  -e POSTGRES_USER=postgres `
  -e POSTGRES_PASSWORD=postgres `
  -e POSTGRES_DB=academiq `
  -p 5433:5432 `
  pgvector/pgvector:pg15
```

### Step 2 — Pull Ollama Models

Make sure Ollama is running (`ollama serve` if not), then:

```bash
ollama pull llama3.2:3b        # ~2 GB — the chat model
ollama pull nomic-embed-text   # ~274 MB — the embedding model

```

### Step 3 — Install Python Dependencies

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---|---|
| `psycopg2-binary` | PostgreSQL driver |
| `pgvector` | Registers the `VECTOR` type with psycopg2 |
| `PyPDF2` | PDF text extraction |
| `beautifulsoup4` | HTML/HTM text extraction |
| `lxml` | HTML parser backend for BeautifulSoup |

### Step 4 — Ingest the Knowledge Base

```bash
python setup_db.py
```

This script runs four steps automatically — **no manual database setup required**:

1. **[1/4] Check Ollama** — Calls `GET /api/tags` on `http://localhost:11434` to verify Ollama is running and the `nomic-embed-text` embedding model has been pulled. Exits with an error if either check fails.

2. **[2/4] Connect to PostgreSQL** — Opens a `psycopg2` connection to the Docker container at `localhost:5433` using the credentials in the config block. Exits with an error if the container is not running.

3. **[3/4] Set up schema** — Runs the following SQL automatically:
   - `CREATE EXTENSION IF NOT EXISTS vector` — enables the pgvector extension inside the `academiq` database (required before any `VECTOR` column or index can be used)
   - Registers the pgvector type with the Python `psycopg2` driver (`register_vector`)
   - `CREATE TABLE IF NOT EXISTS document_chunks` — creates the table with columns `id`, `source`, `file_type`, `content`, and `embedding VECTOR(768)`
   - `CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx` — creates an IVFFlat cosine-similarity index with `lists = 10` for fast nearest-neighbour search
   - `DELETE FROM document_chunks` — clears all previously ingested chunks so re-running is always safe

4. **[4/4] Ingest files** — Iterates every supported file in `knowledge_base/` (`.txt`, `.md`, `.html`, `.htm`, `.pdf`). For each file it:
   - Extracts plain text (via BeautifulSoup for HTML, PyPDF2 for PDF, plain read for `.txt`/`.md`)
   - Splits the text into overlapping 500-character chunks (80-character overlap, boundary-aware)
   - Calls `POST /api/embeddings` on Ollama for each chunk to produce a 768-dimensional vector
   - Inserts each `(source, file_type, content, embedding)` row into `document_chunks`

You will see per-file progress. Re-running is safe — old data is always cleared first.

```
==================================================
  AcademiQ - Knowledge Base Ingestion
==================================================

[1/4] Checking Ollama...
  [OK] Ollama running, model 'nomic-embed-text' found.

[2/4] Connecting to PostgreSQL...
  [OK] Connected to academiq on localhost:5433

[3/4] Setting up schema...
  [OK] pgvector extension enabled.
[OK] Database schema ready.
[OK] Cleared existing chunks.

[4/4] Ingesting files from 'knowledge_base/'...

  -> academic_integrity.txt (.txt)
    4 chunk(s) to embed...
    [OK] 4 chunks stored from academic_integrity.txt

  -> grading_policy.txt (.txt)
    ...
==================================================
  DONE: 18 chunks from 4 file(s)
  You can now start the server: python server.py
==================================================
```

### Step 5 — Start the Server

```bash
python server.py
```

```
==================================================
  AcademiQ — Local AI Server
  Open: http://localhost:3000
==================================================
  Ollama (llama3.2:3b):  [OK] Ready
  pgvector DB:           [OK] Ready
==================================================
```

### Step 6 — Open the App

Navigate to **http://localhost:3000** in your browser.

Try these sample questions to verify everything is working:
- *"What is the penalty for plagiarism?"*
- *"When are Dr. Phunde's office hours?"*
- *"How do I calculate my GPA?"*
- *"What is the deadline to withdraw from a course?"*

Each answer should include a citation pill showing which document was retrieved.

---

## Alternative — Node.js Server

The Node.js server proxies `/api/chat` to the Anthropic Claude API. It has **no RAG**, no vector database, and no local models. Answers come entirely from Claude's training data.

Use this for a quick demo without Docker or Ollama.

### Setup

1. Open `server.js` and replace the placeholder:
   ```js
   const ANTHROPIC_API_KEY = "sk-ant-your-key-here";
   ```

2. Start the server:
   ```bash
   node server.js
   ```

3. Open **http://localhost:3000**

> **Limitation:** The Knowledge Base modal will show no documents and the RAG Inspector will have no chunks to display, since there is no vector database backing this server.

---

## API Reference

All endpoints are served by `server.py`. The frontend (`chat.js`) calls these from the browser.

---

### `GET /api/status`

Health check for all backend services. Called on page load and every 20 seconds by the status badge.

**Response:**
```json
{
  "ollama": true,
  "db": true,
  "doc_count": 4,
  "chat_model": "llama3.2:3b",
  "embed_model": "nomic-embed-text",
  "ready": true
}
```

| Field | Type | Description |
|---|---|---|
| `ollama` | bool | Whether Ollama is reachable and both models are present |
| `db` | bool | Whether PostgreSQL is reachable and has at least one chunk |
| `doc_count` | int | Number of distinct source documents in the database |
| `ready` | bool | `true` only when both `ollama` and `db` are `true` |

---

### `GET /api/documents`

Returns all ingested documents with their chunk counts.

**Response:**
```json
{
  "documents": [
    { "source": "academic_integrity.txt", "file_type": "txt", "chunks": 4 },
    { "source": "grading_policy.txt",     "file_type": "txt", "chunks": 6 }
  ]
}
```

---

### `POST /api/chat`

Main endpoint. Runs the full RAG pipeline and returns an LLM-generated reply.

**Request body:**
```json
{
  "topic": "study",
  "messages": [
    { "role": "user",      "content": "What are the best study techniques?" },
    { "role": "assistant", "content": "Great question! ..." },
    { "role": "user",      "content": "How about for math specifically?" }
  ]
}
```

| Field | Type | Description |
|---|---|---|
| `topic` | string | One of: `general`, `study`, `exams`, `career`, `writing`, `stress` |
| `messages` | array | Full conversation history. The last entry is the new message. |

**Response:**
```json
{
  "content": [{ "type": "text", "text": "Based on your grading policy..." }],
  "sources": ["grading_policy.txt"],
  "rag_details": [
    {
      "source": "grading_policy.txt",
      "file_type": "txt",
      "content": "Students who achieve a semester GPA of 3.50...",
      "score": 0.821
    }
  ],
  "model": "llama3.2:3b"
}
```

| Field | Description |
|---|---|
| `content[0].text` | The LLM-generated reply |
| `sources` | Deduplicated list of source filenames used as RAG context |
| `rag_details` | Full chunk content and cosine similarity scores (shown in RAG Inspector) |
| `model` | The Ollama model that generated the reply |

---

### `POST /api/upload`

Uploads, saves, and ingests a new document into pgvector. Immediately available for RAG after the call returns.

**Request body:**
```json
{
  "filename": "new_policy.pdf",
  "data": "data:application/pdf;base64,JVBERi0xLjQ..."
}
```

The `data` field accepts either a plain base64 string or a full data URI (the `data:...;base64,` prefix is automatically stripped).

**Response:**
```json
{
  "success": true,
  "filename": "new_policy.pdf",
  "chunks": 12,
  "message": "Successfully indexed 12 chunks into database."
}
```

> If a document with the same filename already exists, its old chunks are deleted before re-ingestion. This makes re-uploading an updated version of a file safe.

---

### `POST /api/delete_document`

Removes a document's chunks from the database and deletes the file from `knowledge_base/`.

**Request body:**
```json
{ "filename": "old_policy.txt" }
```

**Response:**
```json
{ "success": true, "filename": "old_policy.txt" }
```

---

## Knowledge Base

The `knowledge_base/` directory ships with four sample documents representing typical university institutional content.

| File | Contents |
|---|---|
| `academic_integrity.txt` | Definition of plagiarism and cheating; penalty tiers (zero on assignment → automatic F for course → suspension → expulsion); collaboration rules; citation guidance (APA, MLA, Chicago); Writing Center resources |
| `faculty_hours.txt` | Office hours directory — Dr. Smith (Computer Science, Room 402, Mon/Wed 2–4pm) and Prof. Johnson (Mathematics, Room 215, Tue/Thu 10am–12pm) |
| `grading_policy.txt` | GPA calculation (A=4.0, B=3.0, C=2.0, D=1.0, F=0.0); academic probation and suspension rules (GPA < 2.0); grade forgiveness program (repeat up to 3 courses); Dean's List requirements (3.5+ GPA, 12+ graded credits, no F or Incomplete) |
| `registration_faq.txt` | Registration windows by class standing (seniors first, freshmen last); add/drop period (first 7 calendar days, full refund); course withdrawal window (weeks 2–10, W grade recorded, no GPA impact, no refund, no withdrawals after week 10); credit load limits (standard 15–16, max 18, overload up to 21 with 3.2+ GPA); prerequisite waiver process |

### Adding Your Own Documents

**Via the web UI (no server restart required):**
1. Open the **Knowledge Base & Upload** panel in the sidebar.
2. Drag and drop a file onto the upload area, or click to browse.
3. The file is chunked, embedded, and indexed live. A success banner confirms the chunk count.

**Via the filesystem (batch re-ingest):**
1. Copy `.txt`, `.md`, `.html`, or `.pdf` files into `knowledge_base/`.
2. Re-run `python setup_db.py` to rebuild the entire index.

**Tips for best results:**
- Use clear headings and short paragraphs — the chunker respects sentence boundaries.
- Use text-based PDFs; scanned PDFs (images of text) are not supported (no OCR).
- One policy or topic per file makes source citations more meaningful.
- Filenames become the citation label shown to students — use descriptive names like `financial_aid_policy.txt`.

---

## Configuration Reference

All tunable constants are defined at the top of `server.py` (and mirrored in `setup_db.py`). No environment variables are required for the default local setup.

| Constant | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama REST API endpoint |
| `OLLAMA_CHAT_MODEL` | `llama3.2:3b` | Model used for chat completions |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Model used for generating embeddings |
| `EMBED_DIM` | `768` | Embedding vector dimension (must match the embed model) |
| `PG_HOST` | `localhost` | PostgreSQL hostname |
| `PG_PORT` | `5433` | PostgreSQL port (Docker maps container 5432 → host 5433) |
| `PG_DB` | `academiq` | Database name |
| `PG_USER` | `postgres` | Database user |
| `PG_PASS` | `postgres` | Database password |
| `TOP_K` | `3` | Maximum number of chunks retrieved per query |
| `KB_DIR` | `knowledge_base` | Directory scanned by `setup_db.py` for source documents |
| `CHUNK_SIZE` | `500` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `80` | Overlap characters between consecutive chunks |
| `PORT` | `3000` | HTTP port the server listens on |

**Relevance threshold (in `retrieve_context`):** Only chunks with cosine similarity ≥ `0.3` are used. This constant is defined inline in the `retrieve_context` function.

### Tuning Advice

| Goal | Change |
|---|---|
| More context per answer (at the cost of slower/longer prompts) | Increase `TOP_K` to 5 or 6 |
| Fewer off-topic chunks injected | Raise the similarity threshold from `0.3` to `0.45` |
| Larger documents without truncation | Increase `CHUNK_SIZE` to 800 and `CHUNK_OVERLAP` to 120 |
| Faster startup / smaller model | Swap `OLLAMA_CHAT_MODEL` to `phi4-mini` or `gemma3:2b` |

---

## RAG Inspector

The RAG Inspector is a transparency feature that lets students and developers see exactly what the AI "read" before generating its answer.

When a response cites a document, a **citation pill** appears below the reply:

```
📄 grading_policy.txt    📄 academic_integrity.txt
```

Clicking a pill opens the **RAG Inspector modal**, which shows:

- The **exact text chunks** retrieved from pgvector for that source
- The **cosine similarity percentage** for each chunk (e.g., `Cosine Similarity: 82.1%`)
- The **chunk number** within that document

This makes the RAG pipeline fully auditable — students can verify that answers are grounded in real institutional documents rather than AI invention. It also serves as a debugging tool when adding new documents to the knowledge base.

The modal data comes from the `rag_details` field in the `/api/chat` response.

---

## Contributing & Extending

### Adding a New Advisor Topic

1. **Add a system prompt** in `server.py`:
   ```python
   SYSTEM_PROMPTS["research"] = (
       "You are AcademiQ, specializing in research methodology. "
       "Help students with literature reviews, citation management, "
       "research design, and finding credible sources. "
       "Give concrete, practical guidance."
   )
   ```

2. **Add a nav button** in the sidebar section of `index.html`:
   ```html
   <button class="nav-item" onclick="setTopic('research')">
     <i class="ti ti-microscope"></i>
     <span>Research Methods</span>
   </button>
   ```

3. **Register the label** in the `topicNames` map in `js/chat.js`:
   ```js
   const topicNames = {
     ...
     research: "Research Methodology"
   };
   ```

4. Optionally upload relevant documents to the knowledge base.

---

### Swapping the Chat Model

```bash
ollama pull mistral          # or phi4-mini, gemma3:4b, qwen2.5:3b, etc.
```

Update `OLLAMA_CHAT_MODEL` in `server.py` and restart. Embedding model can be changed independently, but changing `OLLAMA_EMBED_MODEL` requires re-running `setup_db.py` to re-embed all documents — embeddings from different models are not compatible.

---

### Scaling the Vector Index

For large knowledge bases (thousands of documents):

- **IVFFlat**: Increase `lists` in `setup_db.py`. Rule of thumb: `lists ≈ sqrt(number_of_rows)`.
- **HNSW** (higher recall, pgvector 0.5+): Replace the index type for better accuracy at scale:
  ```sql
  CREATE INDEX document_chunks_embedding_idx
  ON document_chunks
  USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);
  ```

---

### Securing the Server for Shared Use

The default configuration is designed for local single-user use. If you deploy AcademiQ for a team:

- Change `PG_PASS` to a strong password.
- Remove the wildcard `Access-Control-Allow-Origin: *` header and replace with your specific domain.
- Run the server behind a reverse proxy (nginx/Caddy) with HTTPS.
- Move credentials to environment variables instead of hard-coded constants.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Frontend | HTML5 / CSS3 / Vanilla JavaScript | Single-page chat UI — no framework, no build step |
| Styling | CSS Custom Properties | Full dark/light theme switching |
| Icons | [Tabler Icons](https://tabler.io/icons) | UI iconography (webfont) |
| Typography | JetBrains Mono + Plus Jakarta Sans | Code and prose fonts (Google Fonts) |
| Python Backend | Python 3.9+ (`http.server`) | Primary server, RAG pipeline orchestration |
| Node.js Backend | Node.js 18+ | Lightweight Anthropic cloud proxy (alternative) |
| Local LLM | [Ollama](https://ollama.com) + `llama3.2:3b` | Privacy-first LLM inference |
| Embeddings | `nomic-embed-text` via Ollama | 768-dim semantic text embeddings |
| Vector DB | PostgreSQL 15 + [pgvector](https://github.com/pgvector/pgvector) | Cosine similarity search with IVFFlat index |
| PDF parsing | PyPDF2 | PDF page text extraction |
| HTML parsing | BeautifulSoup4 + lxml | Clean text extraction from HTML files |
| Container | Docker | Portable PostgreSQL + pgvector runtime |

---

## License

MIT — see [LICENSE](LICENSE).

---

## Hands-On RAG — Building AcademiQ From Scratch

This section walks through every concept and every line of work behind AcademiQ as if you were building it yourself from a blank folder, with no AI assistance and no generated scripts. By the end you will understand exactly why each tool was chosen, what it does, and how to wire all the pieces together manually.

---

### Part 1 — What Problem Are We Actually Solving?

A student asks: *"What is the penalty for plagiarism at my university?"*

A plain LLM like `llama3.2:3b` does not know your university's policy. It was trained on internet data, not your institution's internal documents. It will either hallucinate a plausible-sounding but wrong answer, or admit it does not know.

**The solution is RAG — Retrieval-Augmented Generation.**

Instead of asking the LLM to remember your policies, you:
1. Store all your policy documents in a searchable database.
2. When a student asks a question, search the database for the most relevant passages.
3. Paste those passages into the LLM's prompt as context.
4. The LLM reads the real text and answers accurately.

The LLM never needs to be retrained or fine-tuned. It just needs the right text in front of it at the right moment.

---

### Part 2 — Core Concepts You Must Understand First

#### 2.1 Embeddings — Turning Text Into Numbers

A computer cannot compare the meaning of two sentences directly. But it can compare numbers. An **embedding model** converts any piece of text into a list of floating-point numbers called a **vector**. The magic property is:

> Text with similar meaning produces vectors that point in the same direction in multi-dimensional space.

**Concrete example:**

| Sentence | What it means to a human | Embedding direction |
|---|---|---|
| "What is the penalty for plagiarism?" | Asking about punishment | Points toward vector A |
| "What happens if I cheat on an exam?" | Asking about punishment | Points very close to vector A |
| "How do I register for a course?" | Asking about registration | Points toward a completely different direction |

This means you can find documents relevant to a question even if they use completely different words — as long as they mean the same thing.

AcademiQ uses **`nomic-embed-text`** (via Ollama) which produces **768-dimensional vectors** — a list of 768 numbers per piece of text.

#### 2.2 Vector Similarity — Cosine Distance

Once both your query and your stored documents are vectors, you can measure how similar they are. AcademiQ uses **cosine similarity**:

$$\text{similarity} = 1 - \frac{\vec{A} \cdot \vec{B}}{|\vec{A}||\vec{B}|}$$

- A score of **1.0** means the two texts have identical meaning.
- A score of **0.5** means they are loosely related.
- A score of **0.0** means they are completely unrelated.

AcademiQ only uses chunks with a similarity score **≥ 0.3** — anything below that threshold is considered irrelevant and discarded.

#### 2.3 Chunking — Why You Cannot Store Whole Documents

You cannot embed an entire 20-page policy document as one vector. Two reasons:

1. **Context window limits** — embedding models have a maximum input length.
2. **Precision** — a single vector for 20 pages averages out the meaning too broadly. A question about "plagiarism penalties" would score poorly against a document that also covers "citation formatting" and "grade appeals."

The solution is to split every document into **small, overlapping chunks** — typically 400–600 characters — so each chunk has a tight, specific meaning.

**Overlap matters.** If a sentence is split between two chunks, overlap ensures both chunks contain enough context to be matched.

```
Document text:
"Students who submit work that is not their own will receive a zero
on the assignment. A second offense results in automatic failure..."

Chunk 1 (chars 0–500):
"Students who submit work that is not their own will receive a zero
on the assignment. A second offense results in..."

Chunk 2 (chars 420–920, overlapping by 80 chars):
"...A second offense results in automatic failure of the course
regardless of prior grades."
```

#### 2.4 Vector Database — Storing and Searching Embeddings

A normal SQL database cannot search by semantic meaning. You need a **vector database** — one that stores embedding vectors alongside your text and can run nearest-neighbour queries efficiently.

AcademiQ uses **PostgreSQL with the pgvector extension**. pgvector adds:
- A native `VECTOR(768)` column type.
- Distance operators: `<=>` (cosine), `<->` (Euclidean), `<#>` (inner product).
- Index types: **IVFFlat** (fast approximate search) and **HNSW** (higher recall).

The core SQL query that powers all RAG retrieval:

```sql
SELECT source, file_type, content,
       1 - (embedding <=> $1) AS similarity
FROM document_chunks
WHERE 1 - (embedding <=> $1) >= 0.3
ORDER BY embedding <=> $1
LIMIT 3;
```

`$1` is the query vector (the embedding of the student's question). This query returns the 3 chunks whose stored embeddings are closest in direction to the question's embedding.

#### 2.5 The IVFFlat Index

Without an index, every query would scan every row in the table and compute the distance to every stored vector — a full table scan that gets slower as the database grows.

The **IVFFlat (Inverted File Flat)** index solves this by partitioning the vector space into `N` clusters (called "lists") during build time. At query time, only the nearest clusters are searched, not the entire table.

```sql
CREATE INDEX document_chunks_embedding_idx
ON document_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 10);
```

Rule of thumb: `lists ≈ sqrt(total_rows)`. For a small knowledge base of 20–50 chunks, `lists = 10` is fine.

#### 2.6 The LLM — Generating the Final Answer

After retrieval, the top-K chunks are injected into the LLM's **system prompt** along with instructions to cite the source naturally. The LLM then reads the context and writes a coherent, grounded answer.

AcademiQ uses **`llama3.2:3b`** served locally by Ollama — a 3-billion parameter Meta model that runs on consumer hardware with no internet connection, no API key, and no usage fees.

---

### Part 3 — The Full Pipeline, Step by Step

Here is every step that happens between a student typing a question and seeing an answer:

```
Step 1: Student types "What is the penalty for plagiarism?"

Step 2: chat.js sends POST /api/chat with:
        { topic: "general", messages: [...conversation history...] }

Step 3: server.py receives the request.
        Extracts the last user message: "What is the penalty for plagiarism?"

Step 4: server.py calls Ollama's embed API:
        POST http://localhost:11434/api/embeddings
        { "model": "nomic-embed-text", "prompt": "What is the penalty for plagiarism?" }
        → Returns a 768-dimensional vector, e.g. [0.021, -0.143, 0.887, ...]

Step 5: server.py queries pgvector:
        SELECT source, content, 1-(embedding <=> [query_vector]) AS score
        FROM document_chunks
        WHERE 1-(embedding <=> [query_vector]) >= 0.3
        ORDER BY embedding <=> [query_vector]
        LIMIT 3;
        → Returns 3 chunks from academic_integrity.txt with scores ~0.82, 0.77, 0.71

Step 6: server.py builds the system prompt:
        [Topic persona] + "\n\nRelevant context:\n" + [chunk 1 text] + [chunk 2 text] + [chunk 3 text]

Step 7: server.py calls Ollama's chat API:
        POST http://localhost:11434/api/chat
        { "model": "llama3.2:3b",
          "messages": [
            { "role": "system", "content": "[system prompt with injected chunks]" },
            { "role": "user", "content": "What is the penalty for plagiarism?" }
          ],
          "stream": false }
        → Returns generated text: "According to the academic integrity policy..."

Step 8: server.py returns to the browser:
        { content: [{ type: "text", text: "..." }],
          sources: ["academic_integrity.txt"],
          rag_details: [{ source: "...", score: 0.82, content: "..." }] }

Step 9: chat.js renders the reply with citation pills.
        Student sees the answer + "📄 academic_integrity.txt" pill.
        Clicking the pill opens the RAG Inspector showing the exact chunks + scores.
```

---

### Part 4 — Building It From Scratch (No Scripts, No AI)

If you were building this project from a blank folder, here is the exact sequence of decisions and manual steps.

#### 4.1 Choose Your Stack

| Layer | Choice | Why |
|---|---|---|
| Frontend | Plain HTML + CSS + vanilla JS | No build step, instant start, full control |
| Backend | Python `http.server` | No framework dependency, pure stdlib HTTP |
| LLM runtime | Ollama | Free, local, one command to run any open-source model |
| Chat model | `llama3.2:3b` | Fast on CPU/GPU, good quality for 3B params |
| Embedding model | `nomic-embed-text` | 768-dim, excellent quality, free |
| Vector storage | PostgreSQL + pgvector | You already know SQL; pgvector adds vector search |
| Container | Docker | Portable, reproducible, no local Postgres install needed |

#### 4.2 Set Up Ollama Manually

```bash
# 1. Download and install Ollama from https://ollama.com/download
# 2. Verify it is running
curl http://localhost:11434/api/tags

# 3. Pull the two models you need
ollama pull llama3.2:3b          # chat generation
ollama pull nomic-embed-text     # text embedding

# 4. Test the embedding API manually
curl http://localhost:11434/api/embeddings \
  -d '{"model": "nomic-embed-text", "prompt": "hello world"}'
# → Returns {"embedding": [0.021, -0.143, ...]} — 768 numbers
```

#### 4.3 Set Up PostgreSQL with pgvector Manually

```bash
# 1. Pull and start the pgvector Docker image
docker run -d \
  --name academiq-db \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=academiq \
  -p 5433:5432 \
  pgvector/pgvector:pg15

# 2. Connect to the database
docker exec -it academiq-db psql -U postgres -d academiq

# 3. Enable the pgvector extension (MUST be done before creating VECTOR columns)
CREATE EXTENSION IF NOT EXISTS vector;

# 4. Create the chunks table
CREATE TABLE document_chunks (
    id        SERIAL PRIMARY KEY,
    source    TEXT NOT NULL,
    file_type TEXT NOT NULL,
    content   TEXT NOT NULL,
    embedding VECTOR(768)
);

# 5. Create the IVFFlat index for fast cosine search
CREATE INDEX document_chunks_embedding_idx
ON document_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 10);

# 6. Verify
\d document_chunks
```

#### 4.4 Write the Chunking Logic

Without a library, write your own chunker. The key rules:
- Split on natural boundaries: `\n\n` first, then `. `, then `\n`, then ` `.
- Never exceed `CHUNK_SIZE` characters (500 is a safe default).
- Always overlap consecutive chunks by `CHUNK_OVERLAP` characters (80) so context is not lost at boundaries.
- Discard any chunk shorter than 40 characters — it is too small to carry useful meaning.

```python
def chunk_text(text, size=500, overlap=80):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            # Try to split at a natural boundary
            for sep in ["\n\n", ". ", "\n", " "]:
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx > start + overlap:
                    end = idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if len(chunk) >= 40:
            chunks.append(chunk)
        start = end - overlap   # move back by overlap to create overlap
    return chunks
```

#### 4.5 Write the Ingestion Loop

For each document in `knowledge_base/`:
1. Read and extract plain text (handle `.txt`, `.md`, `.html`, `.pdf` separately).
2. Call `chunk_text()` to split into chunks.
3. For each chunk, call Ollama's embed API to get a 768-dim vector.
4. Insert `(source, file_type, content, embedding)` into `document_chunks`.

```python
import psycopg2
from pgvector.psycopg2 import register_vector
import urllib.request, json

conn = psycopg2.connect(host="localhost", port=5433,
                        dbname="academiq", user="postgres", password="postgres")
# Enable extension first, then register the Python type
with conn.cursor() as cur:
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
conn.commit()
register_vector(conn)  # tells psycopg2 how to serialize/deserialize VECTOR columns

def embed(text):
    payload = json.dumps({"model": "nomic-embed-text", "prompt": text}).encode()
    req = urllib.request.Request("http://localhost:11434/api/embeddings",
                                 data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["embedding"]

for chunk in chunks:
    vec = embed(chunk)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO document_chunks (source, file_type, content, embedding) VALUES (%s,%s,%s,%s)",
            ("grading_policy.txt", "txt", chunk, vec)
        )
    conn.commit()
```

#### 4.6 Write the Retrieval Function

At query time, embed the user's question and run the cosine search:

```python
def retrieve_context(conn, question, top_k=3, threshold=0.3):
    query_vec = embed(question)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT source, file_type, content,
                   1 - (embedding <=> %s) AS similarity
            FROM document_chunks
            WHERE 1 - (embedding <=> %s) >= %s
            ORDER BY embedding <=> %s
            LIMIT %s
        """, (query_vec, query_vec, threshold, query_vec, top_k))
        return cur.fetchall()   # list of (source, file_type, content, score)
```

#### 4.7 Write the Chat Handler

Combine the system prompt, the retrieved chunks, and the conversation history:

```python
def chat(topic, messages, conn):
    # 1. Get the last user message
    user_question = messages[-1]["content"]

    # 2. Retrieve relevant chunks
    chunks = retrieve_context(conn, user_question)

    # 3. Build system prompt
    system = SYSTEM_PROMPTS[topic]
    if chunks:
        context_text = "\n\n".join(
            f"[Source: {c[0]}]\n{c[2]}" for c in chunks
        )
        system += f"\n\nUse the following context to answer. Cite sources naturally:\n\n{context_text}"

    # 4. Call Ollama chat API
    payload = json.dumps({
        "model": "llama3.2:3b",
        "messages": [{"role": "system", "content": system}] + messages,
        "stream": False
    }).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        result = json.loads(r.read())

    # 5. Return reply + sources + chunk details for the RAG Inspector
    return {
        "content": [{"type": "text", "text": result["message"]["content"]}],
        "sources": list({c[0] for c in chunks}),
        "rag_details": [{"source": c[0], "file_type": c[1], "content": c[2], "score": round(c[3], 3)} for c in chunks]
    }
```

#### 4.8 Serve It Over HTTP

Python's built-in `http.server` is enough for local use. Subclass `BaseHTTPRequestHandler`, parse the URL, dispatch to the right handler, and write JSON responses:

```python
from http.server import HTTPServer, BaseHTTPRequestHandler

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))

        if self.path == "/api/chat":
            response = chat(body["topic"], body["messages"], conn)
            self._json(200, response)

    def _json(self, code, data):
        payload = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(payload))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

HTTPServer(("", 3000), Handler).serve_forever()
```

#### 4.9 Build the Frontend

A single `index.html` with an inline or linked JS file is all that is needed. The key pieces:

1. **Send messages** — `fetch("http://localhost:3000/api/chat", { method: "POST", body: JSON.stringify({ topic, messages }) })`.
2. **Keep conversation history** — maintain a `messages` array in JS; append every user and assistant turn before the next request.
3. **Render citations** — when the response includes `sources`, create a clickable pill element per source. Store `rag_details` in a variable.
4. **RAG Inspector** — clicking a pill filters `rag_details` for that source and renders each chunk with its cosine score in a modal.
5. **Topic switching** — just update a `currentTopic` variable; the selected topic is sent with every chat request.

---

### Part 5 — Why Each Tool Was Chosen

| Tool | Alternative You Might Consider | Why AcademiQ Chose This |
|---|---|---|
| **Ollama** | OpenAI API, Anthropic API | Fully local — no internet, no API key, no cost, no data leaves the machine |
| **llama3.2:3b** | GPT-4, Claude 3, Mistral | Small enough to run on consumer CPU/GPU; good enough quality for Q&A |
| **nomic-embed-text** | OpenAI `text-embedding-3-small` | Free, local, 768 dimensions — matches pgvector setup; excellent quality |
| **PostgreSQL + pgvector** | Chroma, Qdrant, Weaviate, Pinecone | You already know SQL; pgvector is a simple extension, not a new system to learn |
| **IVFFlat index** | HNSW, brute-force scan | Fast for small-to-medium collections; simple to configure; built into pgvector |
| **Python `http.server`** | Flask, FastAPI, Django | Zero dependencies — no framework to install; the stdlib is enough for local use |
| **Vanilla JS** | React, Vue, Angular | No build step; no `npm install`; works by opening a file in a browser |
| **Docker** | Local PostgreSQL install | Portable, reproducible, no version conflicts, one command to start and stop |
| **Chunking by characters** | Sentence splitter, tiktoken tokens | Simple, predictable, no extra dependency; boundary detection is good enough |

---

### Part 6 — Common Pitfalls and How to Avoid Them

| Pitfall | What Goes Wrong | Prevention |
|---|---|---|
| Calling `register_vector()` before `CREATE EXTENSION` | `vector type not found in the database` crash | Always run `CREATE EXTENSION IF NOT EXISTS vector` first, then call `register_vector(conn)` |
| Chunks too large | Embeddings average out the meaning; poor retrieval precision | Keep `CHUNK_SIZE` ≤ 600 characters |
| Chunks too small | Not enough context for the LLM to generate a useful answer | Discard chunks shorter than 40 characters |
| No overlap between chunks | Sentences split at boundaries are never fully retrieved | Always set `CHUNK_OVERLAP` to at least 10–15% of `CHUNK_SIZE` |
| Threshold too low (e.g. 0.1) | Off-topic chunks pollute every prompt; hallucinations increase | Start at 0.3; raise to 0.4–0.5 if you see irrelevant citations |
| Threshold too high (e.g. 0.8) | Nothing is ever retrieved; LLM answers from general knowledge only | Lower to 0.25–0.3 if relevant documents are never cited |
| Changing embed model without re-ingesting | New query vectors are in a different space than stored vectors; retrieval completely fails | Any time you change `OLLAMA_EMBED_MODEL`, re-run `setup_db.py` to rebuild all embeddings |
| Scanned PDFs (image PDFs) | PyPDF2 extracts zero text; documents are silently skipped | Use text-based PDFs or add an OCR step (e.g. `pytesseract`) |
| Container stopped between sessions | `setup_db.py` fails to connect | Always run `docker start academiq-db` before `setup_db.py` or `server.py` |
