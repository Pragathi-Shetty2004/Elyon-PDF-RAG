# 📚 Elyon — Multi-PDF RAG Assistant

Elyon is a **Retrieval-Augmented Generation (RAG) based PDF chatbot** that allows users to upload multiple PDF documents, select which documents to search, and ask questions about their content.

The application uses **FAISS for vector search**, **HuggingFace Sentence Transformers for embeddings**, and **Groq Llama 3.3 70B** for answer generation.

---

## ✨ Features

* 📄 Upload multiple PDF documents
* 🔍 Ask questions about uploaded PDFs
* 🎯 Select specific PDFs for retrieval
* 🧠 Semantic search using HuggingFace embeddings
* ⚡ Fast vector similarity search using FAISS
* 🔄 MMR-based retrieval for diverse relevant chunks
* 💬 Conversation history
* 🏷️ PDF source metadata during retrieval
* 🔐 SHA-256 based duplicate PDF detection
* ♻️ Avoid re-processing already processed PDFs
* 💾 Local FAISS vectorstore
* 🌐 Streamlit-based web interface

---

## 🏗️ Architecture

```text
                    User
                     │
                     ▼
              Streamlit UI
                     │
              Upload PDF(s)
                     │
                     ▼
              SHA-256 Hash
                     │
             ┌───────┴───────┐
             │               │
          Existing          New
             │               │
           Skip            Process
                             │
                             ▼
                       PyPDFLoader
                             │
                             ▼
                    Text Splitting
                             │
                             ▼
                HuggingFace Embeddings
                             │
                             ▼
                       FAISS
                             │
                             ▼
                 Select PDF(s)
                             │
                             ▼
                  Metadata Filtering
                             │
                             ▼
                    MMR Retrieval
                             │
                             ▼
                  Relevant Chunks
                             │
                             ▼
                    Groq Llama 3.3
                             │
                             ▼
                         Answer
```

---

## 🔄 RAG Workflow

### 1. PDF Upload

Users can upload one or more PDF files through the Streamlit interface.

```text
PDF 1 ──┐
PDF 2 ──┼──> Upload
PDF 3 ──┘
```

Uploaded files are stored locally in:

```text
uploaded_pdfs/
```

### 2. Duplicate Detection

Each PDF is processed using a **SHA-256 hash**.

```text
PDF
 ↓
SHA-256
 ↓
Check document registry
 ↓
Already processed?
 ├── YES → Skip
 └── NO  → Process
```

This prevents identical PDFs from being embedded multiple times.

### 3. PDF Processing

New PDFs are loaded using `PyPDFLoader`.

The extracted text is split into smaller chunks using:

```text
chunk_size = 1000
chunk_overlap = 200
```

### 4. Embeddings

Each chunk is converted into a vector using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

### 5. FAISS Vector Database

The embeddings are stored locally using FAISS.

```text
vectorstore/
├── index.faiss
└── index.pkl
```

New documents can be added to the existing vectorstore instead of rebuilding the entire database.

### 6. PDF Selection

Users can select which uploaded PDFs should participate in retrieval.

For example:

```text
☑ Astrology.pdf
☐ Portfolio.pdf
```

The application uses the PDF's metadata to restrict retrieval to the selected documents.

### 7. Retrieval

The question is searched against the selected document chunks.

The application uses **MMR (Maximal Marginal Relevance)** retrieval to obtain relevant and diverse chunks.

### 8. Answer Generation

The retrieved context, conversation history, and user question are sent to:

```text
Groq
  ↓
Llama 3.3 70B
```

The generated answer is displayed in the Streamlit interface.

---

## 🛠️ Tech Stack

| Technology                     | Purpose                           |
| ------------------------------ | --------------------------------- |
| Python                         | Application development           |
| Streamlit                      | Web UI                            |
| LangChain                      | RAG orchestration                 |
| PyPDF                          | PDF text extraction               |
| RecursiveCharacterTextSplitter | Text chunking                     |
| HuggingFace                    | Text embeddings                   |
| FAISS                          | Vector database                   |
| Groq                           | LLM API                           |
| Llama 3.3 70B                  | Answer generation                 |
| python-dotenv                  | Environment variables             |
| uv                             | Python package/project management |

---

## 📁 Project Structure

```text
Elyon/
│
├── app.py
├── ingest.py
├── pyproject.toml
├── uv.lock
├── .gitignore
├── README.md
│
├── uploaded_pdfs/
│
├── vectorstore/
│
└── document_registry.json
```

### Important

The following files/directories are generated locally and should not be committed to GitHub:

```text
.env
uploaded_pdfs/
vectorstore/
document_registry.json
.venv/
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

```bash
cd YOUR_REPOSITORY
```

### 2. Install dependencies

If using `uv`:

```bash
uv sync
```

Or install the required packages manually:

```bash
uv add streamlit python-dotenv langchain langchain-community langchain-core langchain-huggingface langchain-groq langchain-text-splitters sentence-transformers faiss-cpu pypdf
```

---

## 🔑 Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Do **not** commit `.env` to GitHub.

---

## ▶️ Running the Application

Run:

```bash
uv run streamlit run app.py
```

Then open the Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

---

## 💬 Example Usage

Upload:

```text
Astrology.pdf
Portfolio.pdf
```

Select:

```text
☑ Astrology.pdf
☐ Portfolio.pdf
```

Then ask:

```text
What does the report say about my career?
```

The retriever searches only the selected PDF.

You can then switch to:

```text
☐ Astrology.pdf
☑ Portfolio.pdf
```

and ask:

```text
What are my technical skills?
```

---

## 🔐 Security

API credentials are stored in environment variables rather than source code.

The `.gitignore` prevents sensitive and generated files from being committed:

```text
.env
uploaded_pdfs/
vectorstore/
document_registry.json
.venv/
```

---

## 🚀 Future Improvements

Possible improvements include:

* 📑 Page-level source citations
* 🖼️ OCR support for scanned PDFs
* 📊 Retrieval and answer evaluation
* ⚡ Streamlit caching for faster startup
* 🔎 Hybrid keyword + semantic search
* 🎯 Reranking retrieved chunks
* ☁️ Cloud object storage
* 🗄️ Production vector database
* 👥 Multi-user support
* 🚀 Cloud deployment

---

## 🎯 Learning Goals

This project demonstrates the core concepts of a RAG system:

```text
Document Loading
       ↓
Text Chunking
       ↓
Embeddings
       ↓
Vector Database
       ↓
Semantic Retrieval
       ↓
Context Augmentation
       ↓
LLM Generation
```

It also demonstrates practical RAG concepts such as **metadata filtering, MMR retrieval, conversation history, and duplicate document detection**.

---

## 👩‍💻 Author

**Pragathi Shetty**

Computer Science & Engineering

Built as a practical project for learning and implementing **Generative AI, LangChain, and RAG systems**.
