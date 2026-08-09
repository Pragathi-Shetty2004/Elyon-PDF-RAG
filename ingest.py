import os
import json
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ============================================================
# CONFIGURATION
# ============================================================

REGISTRY_FILE = "document_registry.json"


# ============================================================
# CALCULATE SHA-256 HASH
# ============================================================

def calculate_file_hash(file_path: str) -> str:
    """
    Calculate SHA-256 hash of a file.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            data = file.read(8192)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# ============================================================
# LOAD DOCUMENT REGISTRY
# ============================================================

def load_registry() -> dict:
    """
    Load previously processed document hashes.
    """

    if not os.path.exists(REGISTRY_FILE):
        return {}

    with open(REGISTRY_FILE, "r") as file:
        return json.load(file)


# ============================================================
# SAVE DOCUMENT REGISTRY
# ============================================================

def save_registry(registry: dict):
    """
    Save document hashes.
    """

    with open(REGISTRY_FILE, "w") as file:

        json.dump(
            registry,
            file,
            indent=4
        )


# ============================================================
# CREATE / UPDATE VECTORSTORE
# ============================================================

def create_vectorstore(
    pdf_paths: list[str],
    persist_directory: str = "vectorstore"
):

    # --------------------------------------------------------
    # Load registry
    # --------------------------------------------------------

    registry = load_registry()

    new_pdf_paths = []

    skipped_files = []

    # --------------------------------------------------------
    # Check every PDF
    # --------------------------------------------------------

    for pdf_path in pdf_paths:

        file_hash = calculate_file_hash(pdf_path)

        filename = os.path.basename(pdf_path)

        print(f"\nChecking: {filename}")
        print(f"SHA-256: {file_hash}")

        # Already processed?
        if file_hash in registry:

            print(
                f"Skipping '{filename}' "
                f"(already processed)"
            )

            skipped_files.append(filename)

        else:

            print(
                f"New PDF detected: '{filename}'"
            )

            new_pdf_paths.append(
                (pdf_path, file_hash)
            )

    # --------------------------------------------------------
    # If there are no new PDFs
    # --------------------------------------------------------

    if not new_pdf_paths:

        print("\nNo new PDFs to process.")

        return {
            "pdf_count": 0,
            "page_count": 0,
            "chunk_count": 0,
            "skipped_count": len(skipped_files),
            "skipped_files": skipped_files
        }

    # --------------------------------------------------------
    # Load new PDFs
    # --------------------------------------------------------

    all_documents = []

    for pdf_path, file_hash in new_pdf_paths:

        print(
            f"\nLoading: "
            f"{os.path.basename(pdf_path)}"
        )

        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        all_documents.extend(documents)

    print(
        f"\nLoaded {len(all_documents)} pages"
    )

    # --------------------------------------------------------
    # Split into chunks
    # --------------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(
        all_documents
    )

    print(
        f"Created {len(chunks)} chunks"
    )

    # --------------------------------------------------------
    # Create embeddings
    # --------------------------------------------------------

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # --------------------------------------------------------
    # Check whether FAISS already exists
    # --------------------------------------------------------

    faiss_exists = (
        os.path.exists(
            os.path.join(
                persist_directory,
                "index.faiss"
            )
        )
        and
        os.path.exists(
            os.path.join(
                persist_directory,
                "index.pkl"
            )
        )
    )

    # --------------------------------------------------------
    # Add to existing FAISS
    # --------------------------------------------------------

    if faiss_exists:

        print(
            "\nExisting FAISS vectorstore found."
        )

        vectorstore = FAISS.load_local(
            persist_directory,
            embeddings,
            allow_dangerous_deserialization=True
        )

        vectorstore.add_documents(
            chunks
        )

        print(
            "Added new document chunks "
            "to existing FAISS."
        )

    # --------------------------------------------------------
    # Create new FAISS
    # --------------------------------------------------------

    else:

        print(
            "\nNo existing FAISS vectorstore found."
        )

        vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        print(
            "Created new FAISS vectorstore."
        )

    # --------------------------------------------------------
    # Create directory
    # --------------------------------------------------------

    os.makedirs(
        persist_directory,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save FAISS
    # --------------------------------------------------------

    vectorstore.save_local(
        persist_directory
    )

    print(
        f"\nVector database saved to "
        f"'{persist_directory}'"
    )

    # --------------------------------------------------------
    # Update registry
    # --------------------------------------------------------

    for pdf_path, file_hash in new_pdf_paths:

        filename = os.path.basename(pdf_path)

        registry[file_hash] = {
            "filename": filename,
            "path": pdf_path
        }

    save_registry(
        registry
    )

    print(
        "\nDocument registry updated."
    )

    # --------------------------------------------------------
    # Return information to app.py
    # --------------------------------------------------------

    return {
        "pdf_count": len(new_pdf_paths),
        "page_count": len(all_documents),
        "chunk_count": len(chunks),
        "skipped_count": len(skipped_files),
        "skipped_files": skipped_files
    }