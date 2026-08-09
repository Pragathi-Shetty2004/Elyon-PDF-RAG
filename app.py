import os
import warnings

import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from ingest import create_vectorstore


# ============================================================
# CONFIGURATION
# ============================================================

warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("📚 PDF RAG Assistant")

st.write(
    "Upload one or more PDFs and ask questions about "
    "their content using Retrieval-Augmented Generation."
)


# ============================================================
# SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore_ready" not in st.session_state:
    st.session_state.vectorstore_ready = False

if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []


# ============================================================
# SIDEBAR - PDF UPLOAD
# ============================================================

with st.sidebar:

    st.header("📄 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "🔄 Process PDFs",
        use_container_width=True
    )

    st.divider()

    st.subheader("RAG Pipeline")

    st.write("1. 📄 Load PDFs")
    st.write("2. ✂️ Split into chunks")
    st.write("3. 🧠 Create embeddings")
    st.write("4. 🔎 Store in FAISS")
    st.write("5. 🤖 Select PDFs")
    st.write("6. 💬 Ask questions")


# ============================================================
# PROCESS PDFs
# ============================================================

if process_button:

    if not uploaded_files:

        st.sidebar.error(
            "Please upload at least one PDF."
        )

    else:

        with st.spinner(
            "Processing PDFs... This may take some time."
        ):

            try:

                # Create folder for uploaded PDFs
                os.makedirs(
                    "uploaded_pdfs",
                    exist_ok=True
                )

                pdf_paths = []

                # ------------------------------------------------
                # Save uploaded PDFs
                # ------------------------------------------------

                for uploaded_file in uploaded_files:

                    pdf_path = os.path.join(
                        "uploaded_pdfs",
                        uploaded_file.name
                    )

                    with open(pdf_path, "wb") as f:
                        f.write(
                            uploaded_file.getbuffer()
                        )

                    pdf_paths.append(pdf_path)

                # ------------------------------------------------
                # Create FAISS vectorstore
                # ------------------------------------------------

                result = create_vectorstore(
                    pdf_paths,
                    "vectorstore"
                )

                # ------------------------------------------------
                # Update session state
                # ------------------------------------------------

                st.session_state.vectorstore_ready = True

                st.session_state.pdf_names = [
                    file.name
                    for file in uploaded_files
                ]

                # Select all PDFs by default
                st.session_state.selected_pdfs = [
                    file.name
                    for file in uploaded_files
                ]

                # Clear previous conversation
                st.session_state.chat_history = []

                # ------------------------------------------------
                # Success message
                # ------------------------------------------------

                st.sidebar.success(
                    f"Successfully processed "
                    f"{result['pdf_count']} PDF(s)!"
                )

                st.sidebar.info(
                    f"📄 PDFs: {result['pdf_count']}\n\n"
                    f"📑 Pages: {result['page_count']}\n\n"
                    f"🧩 Chunks: {result['chunk_count']}"
                )

            except Exception as e:

                st.sidebar.error(
                    f"Error processing PDFs:\n{str(e)}"
                )


# ============================================================
# PDF SELECTION
# ============================================================

if st.session_state.pdf_names:

    st.sidebar.divider()

    st.sidebar.header("🎯 Select PDFs")

    st.sidebar.caption(
        "Choose which PDFs should be used for retrieval."
    )

    # Initialize selected PDFs if necessary
    if "selected_pdfs" not in st.session_state:

        st.session_state.selected_pdfs = (
            st.session_state.pdf_names.copy()
        )

    selected_pdfs = st.sidebar.multiselect(
        "Search in:",
        options=st.session_state.pdf_names,
        default=st.session_state.selected_pdfs
    )

    # Update session state
    st.session_state.selected_pdfs = selected_pdfs


# ============================================================
# DISPLAY LOADED PDFs
# ============================================================

if st.session_state.pdf_names:

    st.success(
        f"📚 {len(st.session_state.pdf_names)} PDF(s) loaded"
    )

    with st.expander("View uploaded PDFs"):

        for pdf_name in st.session_state.pdf_names:

            if pdf_name in st.session_state.selected_pdfs:

                st.write(
                    f"☑️ {pdf_name}"
                )

            else:

                st.write(
                    f"⬜ {pdf_name}"
                )


# ============================================================
# LOAD FAISS VECTORSTORE
# ============================================================

vectorstore = None

if st.session_state.vectorstore_ready:

    if os.path.exists("vectorstore"):

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectorstore = FAISS.load_local(
            "vectorstore",
            embeddings,
            allow_dangerous_deserialization=True
        )


# ============================================================
# CREATE RETRIEVER
# ============================================================

retriever = None

if vectorstore:

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 6,
            "fetch_k": 20,
            "lambda_mult": 0.5
        }
    )


# ============================================================
# CREATE LLM
# ============================================================

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)


# ============================================================
# PROMPT
# ============================================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant with access to
one or more PDF documents.

Follow these rules:

1. GREETINGS / CASUAL CONVERSATION:

If the user is greeting you or making casual conversation
(for example: "hello", "hi", "how are you", "good morning"),
respond naturally and conversationally.

Do not use the PDF context unless the user asks about it.


2. PDF-RELATED QUESTIONS:

If the user asks about information contained in
the PDF documents, answer using the provided PDF context.

Do not add information that is not present in the
provided PDF context.

If the requested information cannot be found in the
PDF context, respond with:

"I don't know based on the provided PDF."


3. GENERAL QUESTIONS:

If the question is not related to the PDFs, answer
using your general AI knowledge.

Clearly indicate that the answer is based on general
AI knowledge, not information from the provided PDFs.


4. CONVERSATION HISTORY:

Use the conversation history to understand references
to previous questions and answers.

Pay attention to the Source field attached to each
context section.


Be concise, clear and accurate.


PDF Context:
{context}


Conversation History:
{history}
"""
        ),
        (
            "human",
            "Question: {question}"
        )
    ]
)


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.chat_history:

    with st.chat_message("user"):
        st.write(message["question"])

    with st.chat_message("assistant"):
        st.write(message["answer"])


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask something about your PDFs..."
)


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # Check vectorstore
    # --------------------------------------------------------

    if retriever is None:

        with st.chat_message("assistant"):

            st.warning(
                "Please upload and process at least one "
                "PDF first."
            )

    # --------------------------------------------------------
    # Check PDF selection
    # --------------------------------------------------------

    elif not st.session_state.selected_pdfs:

        with st.chat_message("assistant"):

            st.warning(
                "Please select at least one PDF for retrieval."
            )

    else:

        # ----------------------------------------------------
        # Display user question
        # ----------------------------------------------------

        with st.chat_message("user"):

            st.write(question)

        # ----------------------------------------------------
        # Create metadata filter
        # ----------------------------------------------------

        selected_sources = [
            os.path.normpath(
                os.path.join(
                    "uploaded_pdfs",
                    pdf_name
                )
            )
            for pdf_name in st.session_state.selected_pdfs
        ]

        # ----------------------------------------------------
        # Retrieve relevant documents
        # ----------------------------------------------------

        with st.spinner(
            "Searching selected PDFs..."
        ):

            docs = vectorstore.max_marginal_relevance_search(
                question,
                k=6,
                fetch_k=20,
                lambda_mult=0.5,
                filter={
                    "source": {
                        "$in": selected_sources
                    }
                }
            )

        # ----------------------------------------------------
        # Check whether anything was retrieved
        # ----------------------------------------------------

        if not docs:

            answer = (
                "I don't know based on the provided PDF."
            )

            with st.chat_message("assistant"):

                st.write(answer)

        else:

            # ------------------------------------------------
            # Combine context WITH source
            # ------------------------------------------------

            context = "\n\n".join(
                [
                    f"Source: "
                    f"{os.path.basename(doc.metadata.get('source', 'Unknown'))}"
                    f"\n"
                    f"{doc.page_content}"
                    for doc in docs
                ]
            )

            # ------------------------------------------------
            # Conversation history
            # ------------------------------------------------

            history_text = "\n".join(
                [
                    f"User: {item['question']}\n"
                    f"AI: {item['answer']}"
                    for item in st.session_state.chat_history
                ]
            )

            # ------------------------------------------------
            # Format prompt
            # ------------------------------------------------

            final_prompt = prompt.invoke(
                {
                    "context": context,
                    "history": history_text,
                    "question": question
                }
            )

            # ------------------------------------------------
            # Generate answer
            # ------------------------------------------------

            with st.chat_message("assistant"):

                with st.spinner(
                    "Generating answer..."
                ):

                    response = llm.invoke(
                        final_prompt
                    )

                    answer = response.content.strip()

                st.write(answer)

        # ----------------------------------------------------
        # Save conversation
        # ----------------------------------------------------

        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer
            }
        )