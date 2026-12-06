"""Read the PDFs and build the search files.

Run this after adding or changing PDFs in data/pdfs:
    python ingest.py
"""

import pickle

import torch
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def main():
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)

    # Step 1: load every PDF and tag each page with its destination.
    pdf_files = sorted(config.PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDFs found in {config.PDF_DIR}")

    all_pages = []
    for pdf in pdf_files:
        info = config.DESTINATIONS.get(pdf.name)
        if info is None:
            raise ValueError(f"Add '{pdf.name}' to DESTINATIONS in config.py")

        pages = PyPDFLoader(str(pdf)).load()
        for page in pages:
            page.metadata["source"] = pdf.name
            page.metadata["destination"] = info["name"]
            page.metadata["country"] = info["country"]

        all_pages.extend(pages)
        print(f"{pdf.name}: {len(pages)} pages -> {info['name']}")

    # Step 2: cut the pages into small overlapping chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(all_pages)
    for number, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = number
    print(f"Pages: {len(all_pages)} | Chunks: {len(chunks)}")

    # Step 3: turn chunks into embeddings and save them in FAISS.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
        query_encode_kwargs={
            "prompt_name": "web_search_query",
            "normalize_embeddings": True,
        },
    )
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    vectorstore.save_local(str(config.FAISS_DIR))

    # Step 4: save the chunks, and build + save the keyword (BM25) search.
    with open(config.CHUNKS_PKL, "wb") as file:
        pickle.dump(chunks, file)

    bm25 = BM25Retriever.from_documents(chunks)
    with open(config.BM25_PKL, "wb") as file:
        pickle.dump(bm25, file)

    print("Done. Files saved in", config.ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
