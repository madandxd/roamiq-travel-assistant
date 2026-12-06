import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


BASE_DIR = Path(__file__).parent
PDF_DIR = BASE_DIR / "data" / "pdfs"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FAISS_DIR = ARTIFACTS_DIR / "faiss_index"
CHUNKS_PKL = ARTIFACTS_DIR / "chunks.pkl"
BM25_PKL = ARTIFACTS_DIR / "bm25.pkl"

BENCHMARK_DIR = BASE_DIR / "benchmark"
BENCHMARK_QUESTIONS = BENCHMARK_DIR / "questions.json"
BENCHMARK_RESULTS_DIR = BENCHMARK_DIR / "results"


EMBED_MODEL = "microsoft/harrier-oss-v1-0.6b"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L2-v2"
LLM_MODEL = "openai/gpt-oss-120b"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


HYBRID_K = 30          
CANDIDATES = 20        
RERANK_TOP_K = 8       
MAX_COMPARE_DESTINATIONS = 3
PER_DEST_MIN_K = 2     


DESTINATIONS = {
    "dubai.pdf":        {"name": "Dubai",        "country": "United Arab Emirates"},
    "pattaya.pdf":      {"name": "Pattaya",      "country": "Thailand"},
    "bangkok.pdf":      {"name": "Bangkok",      "country": "Thailand"},
    "veitnam.pdf":      {"name": "Vietnam",      "country": "Vietnam"},
    "maldives.pdf":     {"name": "Maldives",     "country": "Maldives"},
    "seoul.pdf":        {"name": "Seoul",        "country": "South Korea"},
    "turkey.pdf":       {"name": "Turkey",       "country": "Turkey"},
    "saudi_arabia.pdf": {"name": "Saudi Arabia", "country": "Saudi Arabia"},
}
