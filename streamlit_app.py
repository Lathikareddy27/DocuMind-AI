
import os
import tempfile
import faiss
import streamlit as st

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from rag_engine import generate_answer


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROFESSIONAL WHITE THEME
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background: #FFFFFF !important;
    color: #252538 !important;
}

header[data-testid="stHeader"] {
    background: #FFFFFF !important;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 5rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E9E9F0 !important;
}

[data-testid="stSidebar"] * {
    color: #333347;
}

.brand {
    font-size: 24px;
    font-weight: 800;
    color: #252538 !important;
    letter-spacing: -1px;
}

.brand-icon {
    color: #7053D6 !important;
}

.sidebar-label {
    color: #9292A3 !important;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-top: 24px;
    margin-bottom: 12px;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: #252538 !important;
}

.stApp p, .stApp label, .stApp li {
    color: #444458;
}

.main-heading {
    color: #252538 !important;
    font-size: 36px;
    font-weight: 800;
    text-align: center;
    letter-spacing: -1.3px;
    margin-bottom: 10px;
}

.sub-heading {
    color: #858599 !important;
    text-align: center;
    font-size: 14px;
    margin-bottom: 35px;
}

/* WELCOME ICON */

.welcome-icon {
    width: 65px;
    height: 65px;
    background: #F0ECFF;
    border: 1px solid #DDD3FF;
    border-radius: 19px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    color: #7053D6;
    margin: 55px auto 20px auto;
}

/* BUTTONS */

.stButton button {
    background: #FFFFFF !important;
    color: #414157 !important;
    border: 1px solid #E4E4ED !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    transition: 0.2s ease;
}

.stButton button:hover {
    background: #F4F0FF !important;
    color: #7053D6 !important;
    border-color: #C9B9F5 !important;
}

.stButton button[kind="primary"] {
    background: #7053D6 !important;
    color: #FFFFFF !important;
    border: 1px solid #7053D6 !important;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1px dashed #CFCBD9 !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

[data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
}

[data-testid="stFileUploader"] * {
    color: #444458 !important;
}

/* CHAT MESSAGES */

[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid #E9E9F0 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 2px 8px rgba(30, 30, 60, 0.025);
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #303044 !important;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    color: #252538 !important;
}

[data-testid="stChatMessage"] strong {
    color: #252538 !important;
}

/* CHAT INPUT */

[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 1px solid #DEDEE9 !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 15px rgba(30, 30, 60, 0.04);
}

[data-testid="stChatInput"] textarea {
    background: #FFFFFF !important;
    color: #252538 !important;
    -webkit-text-fill-color: #252538 !important;
    caret-color: #7053D6 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #9999AA !important;
    -webkit-text-fill-color: #9999AA !important;
}

/* CHAT INPUT BUTTON */

[data-testid="stChatInput"] button {
    background: #7053D6 !important;
    color: #FFFFFF !important;
    border-radius: 9px !important;
}

/* EXPANDER */

[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #E6E6EF !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary {
    color: #333347 !important;
}

/* INPUT FIELDS */

.stTextInput input,
.stTextArea textarea {
    background: #FFFFFF !important;
    color: #252538 !important;
    border: 1px solid #DEDEE9 !important;
}

/* STATUS */

.status-pill {
    display: inline-block;
    background: #EAF7EF;
    color: #21834D !important;
    border: 1px solid #CDEBD8;
    padding: 6px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
}

/* DIVIDERS */

hr {
    border-color: #EAEAF0 !important;
}

/* CAPTIONS */

[data-testid="stCaptionContainer"] {
    color: #858599 !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #9999AA;
    font-size: 11px;
    padding-top: 35px;
    line-height: 2;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "index": None,
    "chunks": [],
    "documents": [],
    "history": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. LOAD EMBEDDING MODEL
# =====================================================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# =====================================================
# 5. EXTRACT PDF TEXT
# =====================================================

def extract_text(pdf_file):

    reader = PdfReader(pdf_file)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# =====================================================
# 6. CREATE TEXT CHUNKS
# =====================================================

def create_chunks(pages, filename):

    chunks = []

    chunk_size = 150
    overlap = 30

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():

                chunks.append({
                    "source": filename,
                    "page": page["page"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


# =====================================================
# 7. PROCESS PDF DOCUMENTS
# =====================================================

def process_documents(uploaded_files):

    all_chunks = []
    document_names = []

    for uploaded_file in uploaded_files:

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())

                temp_path = temp_file.name

            pages = extract_text(temp_path)

            chunks = create_chunks(
                pages,
                uploaded_file.name
            )

            if chunks:

                all_chunks.extend(chunks)

                document_names.append(
                    uploaded_file.name
                )

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    if not all_chunks:

        raise ValueError(
            "No readable text found. Please upload text-based PDFs."
        )

    model = load_model()

    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    st.session_state.index = index

    st.session_state.chunks = all_chunks

    st.session_state.documents = document_names

    st.session_state.history = []


# =====================================================
# 8. SEMANTIC SEARCH + GEMINI RAG
# =====================================================

def ask_question(query):

    model = load_model()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    faiss.normalize_L2(query_embedding)

    index = st.session_state.index

    chunks = st.session_state.chunks

    top_k = min(3, len(chunks))

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    retrieved_chunks = []

    source_details = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[idx]

        retrieved_chunks.append(chunk)

        source_details.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": float(score)
        })

    if not retrieved_chunks:

        raise ValueError(
            "No relevant document passages were found."
        )

    answer = generate_answer(
        query,
        retrieved_chunks
    )

    return answer, source_details


# =====================================================
# 9. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand"><span class="brand-icon">◈</span> DocuMind AI</div>',
        unsafe_allow_html=True
    )

    st.caption("INTELLIGENT DOCUMENT WORKSPACE")

    st.divider()

    st.markdown(
        '<div class="sidebar-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "＋  New conversation",
        use_container_width=True
    ):

        st.session_state.history = []

        st.rerun()

    st.markdown(
        '<div class="sidebar-label">DOCUMENT LIBRARY</div>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if st.button(
        "Process documents",
        use_container_width=True,
        type="primary"
    ):

        if uploaded_files:

            try:

                with st.spinner(
                    "Building your knowledge base..."
                ):

                    process_documents(uploaded_files)

                st.success(
                    "Knowledge base created successfully!"
                )

            except Exception as error:

                st.error(
                    f"Processing failed: {error}"
                )

        else:

            st.warning(
                "Please upload PDF documents first."
            )

    if st.session_state.documents:

        st.markdown(
            '<div class="sidebar-label">PROCESSED DOCUMENTS</div>',
            unsafe_allow_html=True
        )

        for document in st.session_state.documents:

            st.markdown(
                f"📄 {document}"
            )

        st.caption(
            f"{len(st.session_state.chunks)} passages indexed"
        )

    else:

        st.caption(
            "No documents uploaded yet."
        )

    st.divider()

    st.markdown(
        '<div class="sidebar-label">RECENT CONVERSATIONS</div>',
        unsafe_allow_html=True
    )

    for item in reversed(
        st.session_state.history[-5:]
    ):

        st.caption(
            "💬 " + item["question"][:35]
        )

    st.divider()

    if st.session_state.index is not None:

        st.markdown(
            '<span class="status-pill">● Knowledge base ready</span>',
            unsafe_allow_html=True
        )

    else:

        st.caption(
            "○ Waiting for documents"
        )

    if st.button(
        "Clear workspace",
        use_container_width=True
    ):

        st.session_state.index = None
        st.session_state.chunks = []
        st.session_state.documents = []
        st.session_state.history = []

        st.rerun()

    st.divider()

    st.caption(
        "Powered by Gemini · FAISS · Python"
    )


# =====================================================
# 10. MAIN SCREEN
# =====================================================

if not st.session_state.history:

    st.markdown(
        '<div class="welcome-icon">✦</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-heading">Your knowledge, one question away.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-heading">Ask questions. Explore documents. Get intelligent answers.</div>',
        unsafe_allow_html=True
    )

else:

    st.markdown("### Document Assistant")

    st.caption(
        "Your intelligent document question-answering workspace"
    )


# =====================================================
# 11. DISPLAY CHAT HISTORY
# =====================================================

for item in st.session_state.history:

    with st.chat_message("user"):

        st.markdown(
            item["question"]
        )

    # FIXED: Use Streamlit's default assistant avatar.
    with st.chat_message("assistant"):

        st.markdown(
            item["answer"]
        )

        with st.expander(
            "View source references"
        ):

            for i, source in enumerate(
                item["sources"],
                start=1
            ):

                st.markdown(
                    f"**Source {i}: {source['source']} · Page {source['page']}**"
                )

                st.caption(
                    f"Similarity score: {source['score']:.4f}"
                )

                st.write(
                    source["text"]
                )

                if i < len(item["sources"]):
                    st.divider()


# =====================================================
# 12. CHAT INPUT
# =====================================================

if st.session_state.index is None:

    st.info(
        "Upload and process your PDF documents from the sidebar to start asking questions."
    )

else:

    query = st.chat_input(
        "Ask anything about your documents..."
    )

    if query:

        with st.spinner(
            "Searching documents and generating your answer..."
        ):

            try:

                answer, sources = ask_question(query)

                st.session_state.history.append({

                    "question": query,

                    "answer": answer,

                    "sources": sources

                })

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to generate answer: {error}"
                )


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        DOCUMIND AI · INTELLIGENT DOCUMENT RETRIEVAL
        <br>
        Built with Python · FAISS · Sentence Transformers · Gemini
    </div>
    """,
    unsafe_allow_html=True
)
