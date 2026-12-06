# RoamIQ – Docker local setup

This setup runs the existing RoamIQ FastAPI backend and Streamlit frontend as two Docker Compose services. It keeps the current RAG implementation and prebuilt FAISS/BM25 artifacts; it does not add the future Google Drive ingestion endpoint yet.

## Prerequisites

- Docker Desktop installed and running (Windows/macOS), or Docker Engine + Docker Compose plugin (Linux).
- The `GROQ_API_KEY` in `backend/.env`.

The project archive already contained `backend/.env`. Keep that file local and do not commit it or share it. For a fresh checkout, create `backend/.env` with:

```env
GROQ_API_KEY=your_groq_api_key
```

## Start the application

Run these commands from the `RoamIq` project root:

```bash
docker compose up --build -d
docker compose ps
```

The first build installs CPU-only PyTorch and the Python dependencies. On first startup, the backend downloads the embedding and reranker models from Hugging Face. This can take time and requires internet access. The model cache is stored in a named Docker volume so later starts do not need to download the models again.

Open the Streamlit application:

- Frontend: http://localhost:8501
- Backend health check: http://localhost:8000/health
- Backend API documentation: http://localhost:8000/docs

The backend API port is bound to `127.0.0.1` on the host during local development. The frontend accesses it internally at `http://backend:8000` through the Compose network.

## Useful commands

```bash
# Follow logs
docker compose logs -f backend
docker compose logs -f frontend

# Restart after changing Python source
docker compose up --build -d

# Stop containers (persistent volumes and files remain)
docker compose down

# Stop containers and delete the downloaded Hugging Face model cache
# (does not delete the bind-mounted PDFs or artifacts)
docker compose down -v
```

## Persistent data

- `backend/data/pdfs` is bind-mounted to `/app/data/pdfs`.
- `backend/artifacts` is bind-mounted to `/app/artifacts`.
- Hugging Face model downloads live in the `hf_cache` named volume.

For AWS, mount an EBS filesystem on the EC2 host and set `ROAMIQ_PDF_PATH` and `ROAMIQ_ARTIFACTS_PATH` to directories on that filesystem before starting Compose. Copy the existing PDF and artifact contents to those EBS directories before the first startup, because an empty bind-mounted host directory hides the copies baked into the image.

## Notes

- Use one Uvicorn worker for now. The current app keeps the RAG object, evaluation job state and answer traces in process memory.
- The backend is CPU-only in this Docker setup. The embedding and reranker models can use several gigabytes of RAM; ensure Docker Desktop has enough memory allocated.
- The current `backend/ingest.py` rebuilds the full index from all PDFs. Incremental ingestion and an authenticated `/ingest` API will be designed as a separate step before connecting Google Drive through n8n.
- Do not expose port 8000 publicly on AWS. Put the API behind a restricted network path or HTTPS reverse proxy when we configure deployment.
