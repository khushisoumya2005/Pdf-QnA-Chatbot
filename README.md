# 📄 Document Q&A Chatbot (RAG Pipeline)

An interactive, end-to-end **Retrieval-Augmented Generation (RAG)** web application built with **Python**, **LangChain**, **Google Gemini**, and **Streamlit**. Upload any PDF document and ask questions grounded directly in its content—complete with persistent chat history, document metrics, and expandable source context.

---

## ✨ Features

- **PDF Upload & Instant Indexing:** Drag-and-drop any PDF from the sidebar to extract, chunk, embed, and index it in memory.
- **Grounded Answers (Hallucination-Resistant):** Strict prompting instructs Gemini to answer *only* from retrieved document chunks and reply `"I don't know"` for out-of-context questions, while still handling polite greetings naturally.
- **View Retrieved Context (Sources):** Every AI response includes a collapsible **"View Retrieved Context"** panel showing the exact chunks used to generate the answer.
- **Persistent Chat History:** Maintains the full conversation across Streamlit reruns using `st.session_state`, with one-click **Clear Chat History** and **Upload New PDF** controls.
- **Document Metrics Dashboard:** Sidebar displays the active file name, total page count, and total chunk count once indexed.
- **Fast Responses:** Uses `gemini-3.5-flash-lite` for low-latency Q&A instead of heavier reasoning models.

---

## 🏗️ How the RAG Pipeline Works

```text
User uploads PDF
       │
       ▼
1. Document Loading (PyPDFLoader)
       │
       ▼
2. Text Chunking (RecursiveCharacterTextSplitter: chunk_size=1000, overlap=200)
       │
       ▼
3. Vector Embeddings (gemini-embedding-2-preview)
       │
       ▼
4. Vector Store (InMemoryVectorStore)
       │
       ▼
User asks a question ──► Similarity Search (top k=2 chunks)
       │
       ▼
5. Prompt Augmentation (Context + Question + Guardrail Rules)
       │
       ▼
6. Answer Generation (gemini-3.5-flash-lite) ──► Streamlit Chat UI + Source Expander

```


## Live Demo
- **App URL:** *(Add your Streamlit Cloud URL here after deploying)*

### 1. Upload Screen
![Upload Screen](<Screenshot 2026-12-25 215126.png>)

### 2. Chat Interface
![Chat Interface](<Screenshot 2026-12-25 215029.png>)


## Tech Stack
- **Frontend:** Streamlit
- **Framework:** LangChain
- **Models:** Google Gemini (`gemini-embedding-2-preview`, `gemini-3.5-flash-lite`)
- **PDF Parsing:** PyPDF

## Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# Create and activate virtual environment (Windows)
python -m venv env
.\env\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Add your Gemini API key to a .env file
echo GOOGLE_API_KEY="your_api_key_here" > .env

# Run the app
streamlit run app.py