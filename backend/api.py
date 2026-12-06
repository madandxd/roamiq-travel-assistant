"""Run the backend with:  uvicorn api:app --reload --port 8000"""

import json
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import config
import evaluation
from rag import RoamIQ

# ---------- Shared data ----------
state = {}               # holds the RoamIQ object
traces = OrderedDict()   # recent answers, so /score can judge them later

# Status of the current background evaluation job.
job = {"status": "idle", "kind": "", "stage": "", "done": 0, "total": 0, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["rag"] = RoamIQ()   # load all models once at startup
    yield
    state.clear()


app = FastAPI(title="RoamIQ API", version="1.3", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request / response shapes ----------

class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list)
    destination: Optional[str] = None   # the destination card the user selected


class Source(BaseModel):
    file: str
    page: str
    snippet: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: dict[str, float]
    rewritten_question: Optional[str] = None
    plan: Optional[dict] = None
    trace_id: str


class ScoreRequest(BaseModel):
    trace_id: str


# ---------- Chat endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok", "ready": "rag" in state}


@app.get("/destinations")
def destinations():
    # Straight from the manual mapping in config.py.
    return [
        {"file": file, "name": info["name"]}
        for file, info in config.DESTINATIONS.items()
    ]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    history = [turn.model_dump() for turn in request.history]

    try:
        result = state["rag"].ask(
            request.question.strip(),
            history,
            request.destination,
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

    # Save the trace under a new id; keep only the latest 300.
    trace_id = uuid.uuid4().hex[:12]
    traces[trace_id] = result.pop("trace")
    while len(traces) > 300:
        traces.popitem(last=False)

    result["trace_id"] = trace_id
    return result


@app.post("/score")
def score(request: ScoreRequest):
    trace = traces.get(request.trace_id)
    if trace is None:
        raise HTTPException(404, "Answer not found (the server may have restarted).")

    start = time.perf_counter()
    scores = evaluation.judge_answer(
        state["rag"],
        trace["question"],
        trace["answer"],
        trace["top_docs"],
        trace["context"],
    )
    if scores is None:
        raise HTTPException(502, "The judge model did not return a usable score.")

    scores["judge_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return scores


# ---------- Evaluation / benchmark: request shapes ----------

class EvalRunRequest(BaseModel):
    n_questions: int = Field(30, ge=5, le=200)
    judge: bool = False
    regenerate: bool = False


class CustomQuestion(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    destination: Optional[str] = None


class CustomTextRequest(BaseModel):
    text: str = Field("", max_length=20000)


class CustomRunRequest(BaseModel):
    questions: list[CustomQuestion] = Field(..., min_length=1, max_length=50)
    judge: bool = True


class BenchRunRequest(BaseModel):
    judge: bool = True


# ---------- Background jobs ----------

def update_progress(stage, done, total):
    job.update(stage=stage, done=done, total=total)


def run_job(kind, request):
    """Runs in the background so the API does not freeze."""
    rag = state["rag"]
    try:
        if kind == "auto":
            if request.regenerate or not evaluation.EVAL_SET_PATH.exists():
                evaluation.generate_eval_set(rag, request.n_questions, update_progress)
            evaluation.run_evaluation(rag, request.judge, update_progress)

        elif kind == "custom":
            questions = [q.model_dump() for q in request.questions]
            evaluation.run_custom(rag, questions, request.judge, update_progress)

        else:  # "benchmark"
            evaluation.run_benchmark(rag, request.judge, update_progress)

        job.update(status="done", error=None)
    except Exception as error:
        job.update(status="error", error=str(error))


def start_job(kind, request, background_tasks):
    if job["status"] == "running":
        raise HTTPException(409, "An evaluation is already running.")

    job.update(status="running", kind=kind, stage="Starting", done=0, total=0, error=None)
    background_tasks.add_task(run_job, kind, request)
    return job


def read_results(path, name):
    if not path.exists():
        raise HTTPException(404, f"No {name} results yet.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- Automatic evaluation ----------

@app.get("/eval/status")
def eval_status():
    status = dict(job)
    status["eval_set_size"] = len(evaluation.load_eval_set())
    return status


@app.post("/eval/run", status_code=202)
def eval_run(request: EvalRunRequest, background_tasks: BackgroundTasks):
    return start_job("auto", request, background_tasks)


@app.get("/eval/results")
def eval_results():
    return read_results(evaluation.EVAL_RESULTS_PATH, "evaluation")


# ---------- Custom questions ----------

@app.get("/eval/custom/questions")
def eval_custom_questions():
    return {"text": evaluation.load_custom_text()}


@app.put("/eval/custom/questions")
def eval_custom_questions_save(request: CustomTextRequest):
    evaluation.save_custom_text(request.text)
    return {"saved": True}


@app.post("/eval/custom/run", status_code=202)
def eval_custom_run(request: CustomRunRequest, background_tasks: BackgroundTasks):
    return start_job("custom", request, background_tasks)


@app.get("/eval/custom/results")
def eval_custom_results():
    return read_results(evaluation.CUSTOM_RESULTS_PATH, "custom")


# ---------- Benchmark ----------

@app.get("/benchmark/questions")
def benchmark_questions():
    return evaluation.load_benchmark_questions()


@app.post("/benchmark/run", status_code=202)
def benchmark_run(request: BenchRunRequest, background_tasks: BackgroundTasks):
    return start_job("benchmark", request, background_tasks)


@app.get("/benchmark/results")
def benchmark_results():
    return read_results(evaluation.BENCH_RESULTS_JSON, "benchmark")


@app.get("/benchmark/report", response_class=HTMLResponse)
def benchmark_report():
    if not evaluation.BENCH_REPORT_HTML.exists():
        raise HTTPException(404, "No benchmark report yet.")
    return evaluation.BENCH_REPORT_HTML.read_text(encoding="utf-8")
