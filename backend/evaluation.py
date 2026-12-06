"""Evaluate the RAG system: auto test set, custom questions, fixed benchmark, single-answer judge."""
import html, json, random, re, statistics, time
from datetime import datetime
from itertools import zip_longest

import config
from rag import page_label, source_name

EVAL_SET_PATH = config.ARTIFACTS_DIR / "eval_set.json"
EVAL_RESULTS_PATH = config.ARTIFACTS_DIR / "eval_results.json"
CUSTOM_QUESTIONS_PATH = config.ARTIFACTS_DIR / "my_questions.json"
CUSTOM_RESULTS_PATH = config.ARTIFACTS_DIR / "custom_results.json"
BENCH_RESULTS_JSON = config.BENCHMARK_RESULTS_DIR / "benchmark_results.json"
BENCH_REPORT_HTML = config.BENCHMARK_RESULTS_DIR / "benchmark_report.html"

QGEN_PROMPT = """Write ONE travel question answerable ONLY from this passage of the {destination} guide.
Name the specific place/attraction/dish (never "the area" or "the guide") and ask for a concrete fact
(price, time, location, distance). If there is none, return {{"skip": true}}.
Return ONLY JSON: {{"question": "...", "answer": "short answer", "evidence": "one sentence copied EXACTLY from the passage"}}

Passage:
{passage}"""

JUDGE_PROMPT = """You are a strict evaluator of a travel RAG assistant.
Question: {question}
Retrieved passages: {passages}
Full context: {context}
Answer: {answer}

Return ONLY JSON with keys:
"context_relevance": list of 0/1, one per passage (1 = helps answer),
"context_coverage": 0-1, how much of the needed information is in the context,
"faithfulness": 0-1, share of answer claims the context supports (1 if the answer says the context lacks the info),
"answer_relevancy": 0-1, how well the answer addresses the question."""

noop = lambda *args: None


def avg(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def load_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def ask_json(rag, prompt, retries=3):
    """Ask the LLM for JSON; retry after a pause (rate limits)."""
    for attempt in range(retries):
        try:
            return json.loads(re.search(r"\{.*\}", rag.llm.invoke(prompt).content, re.S).group(0))
        except Exception:
            time.sleep(3 * (attempt + 1))


def judge_answer(rag, question, answer, top_docs, context):
    """Score one answer with the LLM judge. Returns None if it fails."""
    passages = "\n".join(f"[{i}] {d.page_content[:600]}" for i, d in enumerate(top_docs, 1))
    data = ask_json(rag, JUDGE_PROMPT.format(
        question=question, passages=passages, context=context[:10000], answer=answer))
    if not data:
        return None

    def num(key):  # a number clamped to 0..1, or None
        try:
            return max(0.0, min(1.0, float(data.get(key))))
        except (TypeError, ValueError):
            return None

    rel = data.get("context_relevance")
    precision = sum(str(x).lower() in ("1", "true") for x in rel) / len(rel) if isinstance(rel, list) and rel else None
    return {"context_precision": precision, "context_recall": num("context_coverage"),
            "faithfulness": num("faithfulness"), "answer_relevancy": num("answer_relevancy")}


def rank_metrics(flags, prefix=""):
    """flags[i] = is the i-th retrieved chunk relevant?"""
    first = next((i for i, f in enumerate(flags, 1) if f), None)
    return {f"{prefix}hit": first is not None, f"{prefix}precision": sum(flags) / max(len(flags), 1),
            f"{prefix}rr": 1 / first if first else 0.0}


def evaluate_one(rag, question, gold_ids=None, evidence=None, source_match=None, judge=False):
    """gold_ids/evidence -> hit, precision, rr.  source_match (filename words) -> source_* versions."""
    result = rag.retrieve(question)
    docs = [d for d, _ in result["top"]]
    context = rag.build_context(result["final"])
    answer, gen_ms = rag.generate(question, context)
    t = result["timings"]
    record = {"question": question, "answer": answer,
              "sources": [{"file": source_name(d.metadata), "page": page_label(d.metadata)} for d in docs],
              "retrieval_ms": t["retrieval_ms"], "rerank_ms": t["rerank_ms"], "generation_ms": gen_ms,
              "total_ms": round(t["retrieval_ms"] + t["rerank_ms"] + gen_ms, 1)}
    if gold_ids:  # chunks overlap, so any chunk containing the gold sentence counts too
        gold = norm(evidence or "\0")
        record.update(rank_metrics([d.metadata["chunk_id"] in gold_ids or gold in norm(d.page_content)
                                    for d in docs]))
    if source_match:
        record.update(rank_metrics(
            [any(w.lower() in source_name(d.metadata).lower() for w in source_match) for d in docs], "source_"))
    if judge:
        record.update(judge_answer(rag, question, answer, docs, context) or {})
    return record


def run_questions(rag, items, kind, judge, progress):
    """items: [{question, gold_ids, evidence, source_match, meta}] -> summary dict."""
    rows = []
    for n, item in enumerate(items, 1):
        progress(kind, n - 1, len(items))
        rows.append({**evaluate_one(rag, item["question"], item.get("gold_ids"), item.get("evidence"),
                                    item.get("source_match"), judge), "id": n, **item["meta"]})
    progress(kind, len(items), len(items))

    mean = lambda key, subset=rows: avg([r.get(key) for r in subset])
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    return {
        "kind": kind, "timestamp": datetime.now().isoformat(timespec="seconds"),
        "num_questions": len(rows), "k": config.RERANK_TOP_K, "judge": judge,
        "retrieval": {k: mean(v) for k, v in {
            "hit_rate": "hit", "precision": "precision", "mrr": "rr", "source_hit_rate": "source_hit",
            "source_precision": "source_precision", "source_mrr": "source_rr",
            "judged_precision": "context_precision", "judged_recall": "context_recall"}.items()},
        "generation": {"faithfulness": mean("faithfulness"),
                       "answer_relevancy": mean("answer_relevancy")} if judge else None,
        "latency_ms": {k: {"avg": mean(k), "p95": sorted(r[k] for r in rows)[max(0, int(len(rows) * 0.95) - 1)]}
                       for k in ("retrieval_ms", "rerank_ms", "generation_ms", "total_ms")},
        "per_group": {g: {"questions": len(sub), "hit_rate": mean("hit", sub),
                          "source_hit_rate": mean("source_hit", sub), "faithfulness": mean("faithfulness", sub),
                          "avg_latency_ms": mean("total_ms", sub)} for g, sub in sorted(groups.items())},
        "per_question": rows,
    }


# ---------- Auto test set ----------
def load_eval_set():
    return load_json(EVAL_SET_PATH, [])


def generate_eval_set(rag, n=30, progress=noop):
    """Make n questions from random chunks, spread evenly across the PDFs."""
    by_pdf = {}
    for c in rag.chunks:
        text = " ".join(c.page_content.split())
        if len(text) > 400 and sum(ch.isalpha() for ch in text) / len(text) > 0.65:  # skip short/number-heavy chunks
            by_pdf.setdefault(source_name(c.metadata), []).append(c)
    for chunks in by_pdf.values():
        random.shuffle(chunks)
    order = [c for group in zip_longest(*by_pdf.values()) for c in group if c]  # round-robin over PDFs

    items = []
    for chunk in order[: n * 4]:  # extra chunks, because some are skipped
        if len(items) >= n:
            break
        progress("Generating test questions", len(items), n)
        pdf = source_name(chunk.metadata)
        name = config.DESTINATIONS.get(pdf, {}).get("name", pdf)
        data = ask_json(rag, QGEN_PROMPT.format(destination=name, passage=chunk.page_content), retries=2)
        if not data or data.get("skip") or norm(str(data.get("evidence", ""))) not in norm(chunk.page_content):
            continue  # skipped, or the evidence isn't really in the chunk
        items.append({"id": len(items) + 1, "question": str(data.get("question", "")).strip(),
                      "answer": str(data.get("answer", "")), "evidence": data["evidence"],
                      "gold_chunk_ids": [chunk.metadata["chunk_id"]], "gold_source": pdf,
                      "gold_page": page_label(chunk.metadata)})
    progress("Generating test questions", len(items), n)
    if not items:
        raise RuntimeError("Could not generate any test questions.")
    save_json(EVAL_SET_PATH, items)
    return items


def run_evaluation(rag, judge=False, progress=noop):
    eval_set = load_eval_set()
    if not eval_set:
        raise RuntimeError("No eval set found. Generate one first.")
    items = [{"question": e["question"], "gold_ids": set(e["gold_chunk_ids"]), "evidence": e["evidence"],
              "source_match": [e["gold_source"]],
              "meta": {"group": e["gold_source"], "gold_page": e["gold_page"],
                       "reference_answer": e["answer"]}} for e in eval_set]
    results = run_questions(rag, items, "auto", judge, progress)
    save_json(EVAL_RESULTS_PATH, results)
    return results


# ---------- Custom questions ----------
def load_custom_text():
    return load_json(CUSTOM_QUESTIONS_PATH, {}).get("text", "")


def save_custom_text(text):
    save_json(CUSTOM_QUESTIONS_PATH, {"text": text})


def run_custom(rag, questions, judge=True, progress=noop):
    """questions: [{"question": "...", "destination": "..." or None}]"""
    items = []
    for q in questions:
        dest = (q.get("destination") or "").strip()
        if q.get("question", "").strip():
            items.append({"question": q["question"].strip(), "source_match": [dest] if dest else None,
                          "meta": {"group": dest.title() or "My questions", "destination": dest or None}})
    if not items:
        raise RuntimeError("No questions to evaluate.")
    results = run_questions(rag, items, "custom", judge, progress)
    save_json(CUSTOM_RESULTS_PATH, results)
    return results


# ---------- Benchmark ----------
def load_benchmark_questions():
    return load_json(config.BENCHMARK_QUESTIONS)


def run_benchmark(rag, judge=True, progress=noop):
    items = [{"question": b["question"], "source_match": b["source_match"],
              "meta": {"group": b["destination"], "destination": b["destination"],
                       "category": b.get("category", "")}} for b in load_benchmark_questions()]
    results = run_questions(rag, items, "benchmark", judge, progress)
    save_json(BENCH_RESULTS_JSON, results)
    BENCH_REPORT_HTML.write_text(html_report(results), encoding="utf-8")
    return results


def html_report(results):
    """Simple HTML page: one row per question."""
    pct = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    keys = ("source_precision", "context_precision", "context_recall", "faithfulness", "answer_relevancy")
    rows = "".join(
        f"<tr><td>{html.escape(r['destination'])}<td>{html.escape(r['question'])}"
        + "".join(f"<td>{pct(r.get(k))}" for k in keys) + f"<td>{r['total_ms'] / 1000:.2f}s</tr>"
        for r in results["per_question"])
    return ("<!doctype html><meta charset=utf-8><title>RoamIQ Benchmark</title>"
            "<style>body{font-family:sans-serif;margin:30px}td,th{padding:6px;border-bottom:1px solid #ccc}</style>"
            f"<h1>RoamIQ Benchmark</h1><p>{results['num_questions']} questions | {results['timestamp']}</p>"
            "<table><tr><th>Destination<th>Question<th>Src prec.<th>Precision<th>Recall<th>Faithful.<th>Relevancy"
            f"<th>Latency</tr>{rows}</table>")
