import pickle
import time

import torch
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

import config
from agents import DestinationRetrievalAgent

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
    You are RoamIQ, an intelligent travel guide assistant.

    Answer the user's question using only the provided travel context.
    Do not invent information.
    Each passage has a Destination label. Never give a fact from one
    destination to another destination.
    Give clear, organized travel recommendations.
    Include source filenames and page numbers when relevant.
    If the context does not answer for a destination, say so plainly.
    """),
    ("human", """
    Question:
    {question}

    Retrieved Context:
    {context}
    """),
])


def source_name(metadata):
    """PDF filename only, e.g. 'dubai.pdf'."""
    source = str(metadata.get("source", "unknown.pdf"))
    return source.replace("\\", "/").split("/")[-1]


def page_label(metadata):
    """Page number as text."""
    return str(metadata.get("page_label", metadata.get("page", 0) + 1))


def get_time_ms(start_time):
    """Milliseconds passed since start_time."""
    return round((time.perf_counter() - start_time) * 1000, 1)


class RoamIQ:
    """Loads everything once, then answers travel questions."""

    def __init__(self):
        if not config.CHUNKS_PKL.exists():
            raise FileNotFoundError("Run `python ingest.py` first.")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Embedding model (must be the same one used in ingest.py).
        embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBED_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
            query_encode_kwargs={
                "prompt_name": "web_search_query",
                "normalize_embeddings": True,
            },
        )

        # Meaning-based search (FAISS).
        self.vectorstore = FAISS.load_local(
            str(config.FAISS_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        self.dense = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.HYBRID_K},
        )

        # All chunks, and keyword search (BM25).
        with open(config.CHUNKS_PKL, "rb") as file:
            self.chunks = pickle.load(file)
        with open(config.BM25_PKL, "rb") as file:
            self.bm25 = pickle.load(file)
        self.bm25.k = config.HYBRID_K

        # Reranker: re-scores chunks so the best ones come first.
        self.reranker = CrossEncoder(
             config.RERANK_MODEL,
             device=device,
             model_kwargs={
                 "torch_dtype": torch.float32
             } if device == "cpu" else {},
             max_length=512,
        )

        # The LLM that writes answers.
        self.llm = ChatGroq(
            model=config.LLM_MODEL,
            temperature=0,
            api_key=config.GROQ_API_KEY,
        )
        self.chain = RAG_PROMPT | self.llm

        self.destination_agent = DestinationRetrievalAgent(self)

    # ---------- Retrieval ----------

    def hybrid_search(self, query, top_k=config.CANDIDATES):
        scores = {}
        docs = {}

        for results in [self.dense.invoke(query), self.bm25.invoke(query)]:
            for rank, doc in enumerate(results, start=1):
                chunk_id = doc.metadata["chunk_id"]
                docs[chunk_id] = doc
                scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)

        best_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [(docs[i], scores[i]) for i in best_ids]

    def rerank(self, query, retrieved, top_k=config.RERANK_TOP_K):
        """Score each (question, chunk) pair with the reranker; keep the best."""
        if not retrieved:
            return []

        pairs = [(query, doc.page_content) for doc, score in retrieved]
        new_scores = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)

        ranked = [(doc, float(s)) for (doc, old), s in zip(retrieved, new_scores)]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def retrieve(self, question):
        """Plain search over all destinations (used by the evaluation code)."""
        start = time.perf_counter()
        candidates = self.hybrid_search(question)
        retrieval_ms = get_time_ms(start)

        start = time.perf_counter()
        top = self.rerank(question, candidates)
        rerank_ms = get_time_ms(start)

        return {
            "candidates": candidates,
            "top": top,
            "final": [doc for doc, score in top],
            "timings": {"retrieval_ms": retrieval_ms, "rerank_ms": rerank_ms},
        }

    # ---------- Answer generation ----------

    @staticmethod
    def build_context(docs, notes=None):
        """Put the chunks in one text, each labelled with destination, file, page."""
        parts = []
        for doc in docs:
            meta = doc.metadata
            label = (
                f"[Destination: {meta.get('destination', 'Unknown')} | "
                f"Source: {source_name(meta)} | Page: {page_label(meta)}]"
            )
            parts.append(label + "\n" + doc.page_content)

        context = "\n\n".join(parts)
        if notes:
            context += "\n\nNotes:\n" + "\n".join(f"- {n}" for n in notes)
        return context

    def generate(self, question, context):
        start = time.perf_counter()
        response = self.chain.invoke({"question": question, "context": context})
        return response.content, get_time_ms(start)

    # ---------- Main flow ----------

    def ask(self, question, history=None, selected=None):
        """Question -> destination retrieval -> answer generation."""
        total_start = time.perf_counter()

        retrieval = self.destination_agent.retrieve(question, history, selected)
        context = self.build_context(retrieval["final"], retrieval["notes"])

        answer, generation_ms = self.generate(question, context)

        sources = []
        seen = set()
        for doc in retrieval["final"]:
            key = (source_name(doc.metadata), page_label(doc.metadata))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "file": key[0],
                    "page": key[1],
                    "snippet": doc.page_content[:220].strip() + "…",
                })

        latency_ms = {
            **retrieval["timings"],
            "generation_ms": generation_ms,
            "total_ms": get_time_ms(total_start),
        }

        return {
            "answer": answer,
            "sources": sources,
            "latency_ms": latency_ms,
            "rewritten_question": None,
            "plan": retrieval["plan"],
            # Kept so /score can calculate answer-quality metrics later.
            "trace": {
                "question": question,
                "answer": answer,
                "top_docs": [doc for doc, _ in retrieval["top"]],
                "context": context,
            },
        }
