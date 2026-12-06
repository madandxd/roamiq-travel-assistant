import time
from langchain_community.retrievers import BM25Retriever
import config

DESTINATION_WORDS = {
    "Dubai": ["dubai", "uae"],
    "Pattaya": ["pattaya"],
    "Bangkok": ["bangkok"],
    "Vietnam": ["vietnam", "veitnam"],
    "Maldives": ["maldives"],
    "Seoul": ["seoul"],
    "Turkey": ["turkey", "turkiye"],
    "Saudi Arabia": ["saudi", "ksa"],
}

COMPARE_WORDS = ["vs", "versus", "compare", "comparison", "difference", "better", "cheaper", "safer"]


def get_time_ms(start_time):
    return round((time.perf_counter() - start_time) * 1000, 1)


def find_destinations(text):
    text = (text or "").lower()
    found = []  # (position, name)
    for name, words in DESTINATION_WORDS.items():
        positions = [text.find(word) for word in words if word in text]
        if positions:
            found.append((min(positions), name))
    found.sort()
    return [name for position, name in found]


# AGENT 1: DESTINATION RETRIEVAL

class DestinationRetrievalAgent:
    def __init__(self, rag):
        self.rag = rag

        self.bm25 = {}
        for name in DESTINATION_WORDS:
            chunks = [c for c in rag.chunks if c.metadata.get("destination") == name]
            if chunks:
                retriever = BM25Retriever.from_documents(chunks)
                retriever.k = config.HYBRID_K
                self.bm25[name] = retriever

    def plan(self, question, history=None, selected=None):
        """Decide which destinations to search."""
        names = find_destinations(question)

        if not names:
            for turn in reversed(history or []):
                if turn.get("role") == "user":
                    names = find_destinations(turn.get("content", ""))
                    if names:
                        break
        if not names and selected:
            names = find_destinations(selected)

        names = names[:config.MAX_COMPARE_DESTINATIONS]

        if len(names) == 0:
            mode = "global"
        elif len(names) == 1:
            mode = "single"
        else:
            mode = "comparison"

        asked_compare = any(word in question.lower().split() for word in COMPARE_WORDS)
        return {
            "mode": mode,
            "comparison": mode == "comparison" and asked_compare,
            "destinations": names,
            "files": [name for name in names],
        }

    def search(self, query, name, top_k):
        """FAISS + BM25 search (reciprocal-rank fusion), limited to one destination."""
        if name is None:  # global search
            dense = self.rag.dense.invoke(query)
            bm25 = self.rag.bm25.invoke(query)
        else:
            dense = self.rag.vectorstore.similarity_search(
                query,
                k=config.HYBRID_K,
                fetch_k=self.rag.vectorstore.index.ntotal,
                filter={"destination": name},
            )
            bm25 = self.bm25[name].invoke(query)

        scores = {}
        docs = {}
        for results in [dense, bm25]:
            for rank, doc in enumerate(results, start=1):
                chunk_id = doc.metadata["chunk_id"]
                docs[chunk_id] = doc
                scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)

        best_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [(docs[i], scores[i]) for i in best_ids]

    def retrieve(self, question, history=None, selected=None):
        plan = self.plan(question, history, selected)
        names = plan["destinations"] or [None]

        # Split the final chunk budget across destinations.
        if len(names) == 1:
            per_dest_k = config.RERANK_TOP_K
        else:
            per_dest_k = max(config.PER_DEST_MIN_K, config.RERANK_TOP_K // len(names))

        retrieval_ms = 0.0
        rerank_ms = 0.0
        all_candidates = []
        all_top = []

        for name in names:
            # Add the destination name so the search stays on topic.
            query = question if name is None else f"{name} {question}"

            start = time.perf_counter()
            candidates = self.search(query, name, config.CANDIDATES)
            retrieval_ms += get_time_ms(start)

            start = time.perf_counter()
            top = self.rag.rerank(query, candidates, top_k=per_dest_k)
            rerank_ms += get_time_ms(start)

            all_candidates.extend(candidates)
            all_top.extend(top)

        return {
            "candidates": all_candidates,
            "top": all_top,
            "final": [doc for doc, _ in all_top],
            "plan": plan,
            "notes": [],
            "timings": {
                "retrieval_ms": round(retrieval_ms, 1),
                "rerank_ms": round(rerank_ms, 1),
            },
        }
