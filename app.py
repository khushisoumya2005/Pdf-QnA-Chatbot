from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore
import streamlit as st
from time import sleep

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="PDF Q&A Chatbot",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .app-header {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        color: #f8fafc;
        margin-bottom: 1.5rem;
        border: 1px solid #334155;
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .app-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }
    .info-card {
        padding: 1.5rem;
        border-radius: 12px;
        background-color: #f8fafc;
        border: 1px dashed #cbd5e1;
        text-align: center;
        color: #334155;
        margin-top: 1rem;
    }
    .doc-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        background-color: #dcfce7;
        color: #166534;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# --- INITIALIZE LLM & SESSION STATE ---
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""
if "page_count" not in st.session_state:
    st.session_state.page_count = 0
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


def document_process(path, file_name):
    # Document loading
    loader = PyPDFLoader(path)
    docs = loader.load()
    page_count = len(docs)

    # Splitting the documents into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(docs)
    chunk_count = len(docs)

    # Embeddings and vector store
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    vector_db = InMemoryVectorStore.from_documents(documents=docs, embedding=embeddings)

    st.session_state.vector_db = vector_db
    st.session_state.document_uploaded = True
    st.session_state.doc_name = file_name
    st.session_state.page_count = page_count
    st.session_state.chunk_count = chunk_count
    st.session_state.messages = []


# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 📂 Document Panel")

    if not st.session_state.document_uploaded:
        file = st.file_uploader(
            label="Upload a PDF document",
            type=["pdf"],
            help="Upload a PDF file to start asking questions.",
        )
        if file:
            with open("uploaded_document.pdf", "wb") as f:
                f.write(file.getvalue())
            with st.spinner("Reading, chunking & indexing PDF..."):
                document_process("./uploaded_document.pdf", file.name)
            st.success("Document processed successfully!")
            sleep(1)
            st.rerun()
    else:
        st.markdown('<span class="doc-badge">● Active Document</span>', unsafe_allow_html=True)
        st.markdown(f"**File:** `{st.session_state.doc_name}`")

        col1, col2 = st.columns(2)
        col1.metric("Pages", st.session_state.page_count)
        col2.metric("Chunks", st.session_state.chunk_count)

        st.divider()
        if st.button("🧹 Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        if st.button("🔄 Upload New PDF", use_container_width=True):
            st.session_state.vector_db = None
            st.session_state.document_uploaded = False
            st.session_state.messages = []
            st.session_state.doc_name = ""
            st.session_state.page_count = 0
            st.session_state.chunk_count = 0
            st.rerun()

    st.divider()
    st.caption("Powered by **LangChain**, **Gemini**, & **Streamlit**")


# --- MAIN HEADER ---
st.markdown("""
<div class="app-header">
    <h1>📄 Document Q&A Chatbot</h1>
    <p>Upload any PDF from the sidebar and ask questions grounded directly in its content.</p>
</div>
""", unsafe_allow_html=True)


# --- EMPTY STATE (Before Upload) ---
if not st.session_state.document_uploaded:
    st.markdown("""
    <div class="info-card">
        <h3>👈 Upload a PDF in the sidebar to get started</h3>
        <p>Once indexed, you can ask questions, summarize sections, compare concepts, and inspect the exact retrieved chunks.</p>
    </div>
    """, unsafe_allow_html=True)

# --- CHAT INTERFACE (After Upload) ---
elif st.session_state.document_uploaded and st.session_state.vector_db:
    if len(st.session_state.messages) == 0:
        st.info(f"**{st.session_state.doc_name}** is ready! Ask anything about it below.")

    # Display chat history
    for onemessage in st.session_state.messages:
        role = onemessage["role"]
        content = onemessage["content"]
        avatar = "🧑" if role == "user" else "🤖"

        with st.chat_message(role, avatar=avatar):
            st.markdown(content)
            if role == "ai" and onemessage.get("sources"):
                with st.expander("📄 View Retrieved Context"):
                    for i, src in enumerate(onemessage["sources"], 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.caption(src)

    # Chat input
    query = st.chat_input(f"Ask a question about {st.session_state.doc_name}...")
    if query:
        # User message
        with st.chat_message("user", avatar="🧑"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})

        # Retrieve & generate answer
        with st.chat_message("ai", avatar="🤖"):
            with st.spinner("Searching document and generating answer..."):
                documents = st.session_state.vector_db.similarity_search(query, k=2)
                context = ""
                sources = []

                for doc in documents:
                    context += doc.page_content + "\n\n"
                    sources.append(doc.page_content)

                prompt = f"""You are a helpful assistant that answers questions based on the context provided.
- If the user greets you (e.g., "hello", "hi", "hey") or says thanks, respond politely and ask how you can help with the document.
- For all other questions, use only the provided context to answer. If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {query}
Answer:"""
                result = llm.invoke(prompt)
                answer_text = (
                    result.content[0]["text"]
                    if isinstance(result.content, list)
                    else result.content
                )

            st.markdown(answer_text)
            with st.expander("📄 View Retrieved Context"):
                for i, src in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(src)

        st.session_state.messages.append({
            "role": "ai",
            "content": answer_text,
            "sources": sources,
        })


