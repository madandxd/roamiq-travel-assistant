"""RoamIQ – Streamlit frontend.  Run: streamlit run app.py   (or run.bat)"""
import html
import os
import re
import time
import uuid
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("ROAMIQ_API_URL", "http://localhost:8000").rstrip("/")
USER_AVATAR, BOT_AVATAR = "🧳", "🧭"
SUGGESTIONS = [
    "🏯  Plan a 3-day itinerary for Seoul",
    "🌴  Best places to visit in Bangkok",
    "🕌  What should I know before visiting Dubai?",
    "🏝️  Top things to do in the Maldives",
]

# The 8 destination guides (one PDF each). rgb = accent colour used for the card, sidebar and banner.
DEST_META = {
    "bangkok":     dict(name="Bangkok",      emoji="🛕", region="Thailand",
                        tag="Temples, street food & buzzing nightlife",
                        chips=["Grand Palace", "Street food", "Markets"], rgb="251,146,60"),
    "dubai":       dict(name="Dubai",        emoji="🏙️", region="United Arab Emirates",
                        tag="Record-breaking skyline, desert & luxury",
                        chips=["Burj Khalifa", "Desert safari", "Souks"], rgb="56,189,248"),
    "maldives":    dict(name="Maldives",     emoji="🏝️", region="Indian Ocean",
                        tag="Overwater villas, coral atolls & turquoise lagoons",
                        chips=["Malé", "Atolls", "Snorkelling"], rgb="45,212,191"),
    "pattaya":     dict(name="Pattaya",      emoji="🏖️", region="Thailand",
                        tag="Beaches, islands & family attractions",
                        chips=["Sanctuary of Truth", "Art in Paradise", "Beaches"], rgb="244,114,182"),
    "saudiarabia": dict(name="Saudi Arabia", emoji="🕌", region="Arabian Peninsula",
                        tag="Ancient heritage, dramatic deserts & modern cities",
                        chips=["Edge of the World", "Heritage", "Deserts"], rgb="234,179,8"),
    "seoul":       dict(name="Seoul",        emoji="🏯", region="South Korea",
                        tag="Palaces, K-culture & incredible street eats",
                        chips=["Gyeongbokgung", "Tteokbokki", "Hanok"], rgb="167,139,250"),
    "turkey":      dict(name="Turkey",       emoji="🎈", region="Türkiye",
                        tag="Istanbul's domes to Cappadocia's balloon skies",
                        chips=["Istanbul", "Cappadocia", "Göreme"], rgb="248,113,113"),
    "veitnam":     dict(name="Vietnam",      emoji="🏮", region="Southeast Asia",
                        tag="Lantern-lit old quarters, street food & green landscapes",
                        chips=["Hanoi", "Street food", "Culture"], rgb="74,222,128"),
}

st.set_page_config(page_title="RoamIQ · AI Travel Guide", page_icon="🧭",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{Path(__file__).with_name('styles.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)

# ================================================================== helpers
def api(method, path, timeout=10, **kw):
    try:
        return requests.request(method, f"{API_URL}{path}", timeout=timeout, **kw)
    except requests.RequestException:
        return None


def api_json(path, timeout=10):
    r = api("GET", path, timeout=timeout)
    return r.json() if r is not None and r.status_code == 200 else None


@st.cache_data(ttl=8)
def backend_ready():
    r = api("GET", "/health", timeout=3)
    return bool(r is not None and r.ok and r.json().get("ready"))


@st.cache_data(ttl=60)
def get_destinations():
    return api_json("/destinations") or []


def fmt_ms(ms):
    return "—" if ms is None else (f"{ms / 1000:.2f}s" if ms >= 1000 else f"{ms:.0f}ms")


def pct(x, digits=0):
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def tone(p):
    return "#2DD4BF" if p >= 0.75 else "#FBBF24" if p >= 0.5 else "#FB7185"


def stream_text(text):
    for tok in re.split(r"(\s+)", text):
        yield tok
        time.sleep(0.005)


def safe_answer_markdown(text):
    """Allow <br> line breaks in model answers, but escape other HTML tags."""
    def clean_tag(match):
        tag = match.group(0)

        # Keep only plain <br>, <br/> and <br /> tags.
        if re.fullmatch(r"<br\s*/?>", tag, flags=re.IGNORECASE):
            return "<br>"

        return html.escape(tag)

    return re.sub(r"<[^>]*>", clean_tag, text)


def new_chat():
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": "New chat", "messages": []}
    st.session_state.current = cid


# ---------- HTML building blocks (single-line strings: no blank lines / indentation) ----------
def ring(v, label, kind="pct", size=70, scale=1.0):
    """Circular gauge. v is 0..1 (or None). `scale` lets a ceiling (e.g. 25%) count as a full ring."""
    if v is None:
        return (f'<div class="ringbox"><div class="ring none" style="--s:{size}px;--p:0"><span>—</span></div>'
                f'<div class="rl">{label}</div></div>')
    fill = max(0.0, min(1.0, v / scale))
    txt = f"{v * 100:.0f}%" if kind == "pct" else f"{v:.2f}"
    return (f'<div class="ringbox"><div class="ring" style="--s:{size}px;--p:{fill * 100:.1f};--c:{tone(fill)}">'
            f'<span>{txt}</span></div><div class="rl">{label}</div></div>')


LAT_PARTS = [("retrieval_ms", "Search", "#38BDF8"),
             ("rerank_ms", "Rerank", "#2DD4BF"),
             ("generation_ms", "LLM", "#FB923C"),
]
RING_KEYS = [("context_precision", "Precision"), ("context_recall", "Recall (est.)"), ("f1", "F1"),
             ("faithfulness", "Faithfulness"), ("answer_relevancy", "Relevancy")]


def latency_bar(lat):
    parts = [(n, lat[k], c) for k, n, c in LAT_PARTS if lat.get(k)]
    tot = sum(v for _, v, _ in parts) or 1
    segs = "".join(f'<div style="width:{v / tot * 100:.2f}%;background:{c}"></div>' for _, v, c in parts)
    legend = "".join(f'<span><i style="background:{c}"></i>{n} <b>{fmt_ms(v)}</b></span>' for n, v, c in parts)
    return f'<div class="lbar">{segs}</div><div class="legend">{legend}</div>'


def metrics_panel(lat, scores=None, scoring=False):
    head = (f'<div class="mp-head"><span class="mp-title">Answer metrics</span>'
            f'<span class="mp-total">⏱ {fmt_ms(lat.get("total_ms"))}</span></div>')
    body, note = "", ""
    if scores:
        body = '<div class="rings">' + "".join(ring(scores.get(k), l) for k, l in RING_KEYS) + "</div>"
        note = ('<div class="mp-note">Scored by an LLM judge against the retrieved passages. '
                'Recall is an estimate (no reference answer).</div>')
    elif scoring:
        body = '<div class="mp-note" style="margin:0 0 10px">⏳ Scoring precision, recall, faithfulness…</div>'
    return f'<div class="mpanel">{head}{body}{latency_bar(lat)}{note}</div>'



EXTRA_CSS = """
.block-container{max-width:1120px !important;}

/* ---------- hero extras ---------- */
.hero-stats{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin:20px 0 4px}
.hero-stats div{padding:10px 20px;border-radius:14px;background:rgba(255,255,255,.04);
  border:1px solid rgba(255,255,255,.08);text-align:center;min-width:120px}
.hero-stats b{display:block;font-size:1.4rem;line-height:1.2;background:linear-gradient(90deg,#2DD4BF,#FB923C);
  -webkit-background-clip:text;background-clip:text;color:transparent}
.hero-stats small{opacity:.65;font-size:.68rem;letter-spacing:.08em;text-transform:uppercase}
.dest-head{margin:30px 0 14px;display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.dest-head h2{margin:0;font-size:1.55rem;font-weight:700;letter-spacing:-.01em}
.dest-head h2 span{background:linear-gradient(90deg,#2DD4BF,#FB923C);-webkit-background-clip:text;
  background-clip:text;color:transparent}
.dest-head p{margin:0;opacity:.6;font-size:.92rem}

/* ---------- destination cards ---------- */
div[class*="st-key-dcard_"]{
  position:relative;overflow:hidden;border-radius:22px;padding:20px 18px 16px !important;
  background:radial-gradient(120% 85% at 100% 0%,rgba(var(--rgb),.30),transparent 62%),
             linear-gradient(170deg,rgba(255,255,255,.055),rgba(255,255,255,.012));
  border:1px solid rgba(var(--rgb),.30);
  transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease;}
div[class*="st-key-dcard_"]:hover{transform:translateY(-5px);border-color:rgba(var(--rgb),.75);
  box-shadow:0 22px 44px -22px rgba(var(--rgb),.8);}
.dc-top{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px}
.dc-emoji{font-size:2.5rem;line-height:1;filter:drop-shadow(0 6px 12px rgba(var(--rgb),.5))}
.dc-region{font-size:.62rem;letter-spacing:.1em;text-transform:uppercase;padding:4px 9px;border-radius:999px;
  background:rgba(var(--rgb),.16);border:1px solid rgba(var(--rgb),.4);color:rgb(var(--rgb));font-weight:600}
.dc-name{font-size:1.4rem;font-weight:700;letter-spacing:-.01em;margin:2px 0 4px}
.dc-tag{font-size:.84rem;opacity:.72;line-height:1.4;min-height:2.4em}
.dc-chips{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0 2px}
.dc-chips span{font-size:.7rem;padding:3px 9px;border-radius:999px;background:rgba(255,255,255,.06);
  border:1px solid rgba(255,255,255,.1)}
div[class*="st-key-dcard_"] .stButton>button{width:100% !important;margin-top:8px;border-radius:12px !important;
  font-weight:600;
  background:rgba(var(--rgb),.14) !important;border:1px solid rgba(var(--rgb),.5) !important;
  color:#fff !important;box-shadow:none !important;transition:all .2s ease}
div[class*="st-key-dcard_"] .stButton>button:hover{background:rgb(var(--rgb)) !important;color:#0b111c !important}

/* ---------- sidebar destination list ---------- */
div[class*="st-key-destlist"]{gap:.4rem !important}
div[class*="st-key-sd_"] .stButton>button{width:100% !important;justify-content:flex-start !important;
  text-align:left !important;border-radius:12px !important;padding:.5rem .75rem !important;
  font-weight:500;box-shadow:none !important;
  background:rgba(255,255,255,.035) !important;border:1px solid rgba(255,255,255,.07) !important;
  transition:all .2s ease}
div[class*="st-key-sd_"] .stButton>button p{text-align:left;margin:0}
div[class*="st-key-sd_off_"] .stButton>button:hover{border-color:rgba(var(--rgb),.7) !important;
  background:rgba(var(--rgb),.12) !important;transform:translateX(3px)}
div[class*="st-key-sd_on_"] .stButton>button{font-weight:700;
  background:linear-gradient(90deg,rgba(var(--rgb),.34),rgba(var(--rgb),.06)) !important;
  border:1px solid rgba(var(--rgb),.7) !important;box-shadow:inset 4px 0 0 rgb(var(--rgb)) !important}

/* ---------- active destination banner (in chat) ---------- */
.dbanner{display:flex;align-items:center;gap:16px;padding:16px 20px;margin:4px 0 18px;border-radius:20px;
  background:radial-gradient(110% 160% at 0% 0%,rgba(var(--rgb),.30),transparent 60%),rgba(255,255,255,.03);
  border:1px solid rgba(var(--rgb),.45)}
.dbanner .e{font-size:2.4rem;filter:drop-shadow(0 6px 12px rgba(var(--rgb),.5))}
.dbanner .t{flex:1;min-width:0}
.dbanner .t small{display:block;font-size:.64rem;letter-spacing:.12em;text-transform:uppercase;
  color:rgb(var(--rgb));font-weight:700}
.dbanner .t b{display:block;font-size:1.3rem;letter-spacing:-.01em}
.dbanner .t span{opacity:.7;font-size:.85rem}
.dbanner .c{display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end;max-width:260px}
.dbanner .c i{font-style:normal;font-size:.7rem;padding:3px 9px;border-radius:999px;
  background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12)}
"""


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def dest_items():
    """The 8 destination guides (plus any extra PDF the API reports)."""
    items = dict(DEST_META)
    for d in get_destinations():
        slug = slugify(d["file"].rsplit(".", 1)[0])
        if slug not in items:
            items[slug] = dict(name=d["name"], emoji="📍", region="Travel guide",
                               tag="Explore this destination guide", chips=[], rgb="148,163,184")
    return items


def accent_css(items):
    rules = "".join(
        f".st-key-dcard_{s},.st-key-sd_on_{s},.st-key-sd_off_{s}{{--rgb:{m['rgb']}}}" for s, m in items.items())
    return f"<style>{EXTRA_CSS}{rules}</style>"


def pick_destination(slug, meta):
    """A destination card / sidebar item was clicked: ask for its overview in the chat."""
    st.session_state.pending = f"Give me an overview of travelling to {meta['name']}"
    st.session_state.pending_dest = slug
    st.rerun()

# ================================================================== state + sidebar
if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat()

ITEMS = dest_items()
st.markdown(accent_css(ITEMS), unsafe_allow_html=True)
current_chat = st.session_state.chats[st.session_state.current]
_clicked = st.session_state.pop("pending_dest", None)
if _clicked:
    current_chat["dest"] = _clicked
active_dest = current_chat.get("dest")

with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🧭</div><div class="name">Roam<span>IQ</span></div></div>'
                '<div class="brand-sub">AI travel &amp; tourism guide</div>', unsafe_allow_html=True)

    if st.button("＋  New chat", key="new_chat"):
        if st.session_state.chats[st.session_state.current]["messages"]:
            new_chat()
        st.rerun()

    st.markdown('<div class="side-label">Recent trips</div>', unsafe_allow_html=True)
    for cid, chat in reversed(list(st.session_state.chats.items())):
        if not chat["messages"] and cid != st.session_state.current:
            continue
        state = "on" if cid == st.session_state.current else "off"
        if st.button(chat["title"][:30], key=f"chat{state}_{cid}"):
            st.session_state.current = cid
            st.rerun()

    st.markdown(f'<div class="side-label">Explore {len(ITEMS)} destinations</div>', unsafe_allow_html=True)
    with st.container(key="destlist"):
        for slug, meta in ITEMS.items():
            state = "on" if slug == active_dest else "off"
            if st.button(f"{meta['emoji']}  {meta['name']}", key=f"sd_{state}_{slug}"):
                pick_destination(slug, meta)

    st.markdown('<div class="side-label">Session</div>', unsafe_allow_html=True)
    all_msgs = [m for c in st.session_state.chats.values() for m in c["messages"] if m["role"] == "assistant"]
    lats = [m["latency_ms"]["total_ms"] for m in all_msgs if m.get("latency_ms")]
    faith = [m["scores"]["faithfulness"] for m in all_msgs if m.get("scores") and m["scores"].get("faithfulness") is not None]
    st.markdown(
        f'<div class="sess"><div><b>{len(lats)}</b><small>answers</small></div>'
        f'<div><b>{fmt_ms(sum(lats) / len(lats)) if lats else "—"}</b><small>avg latency</small></div>'
        f'<div><b>{pct(sum(faith) / len(faith)) if faith else "—"}</b><small>avg faithfulness</small></div>'
        f'<div><b>{"🟢" if backend_ready() else "🔴"}</b><small>{"API online" if backend_ready() else "API offline"}</small></div></div>',
        unsafe_allow_html=True)

    with st.expander("⚙️ Settings"):
        st.toggle("Auto-score every answer", value=True, key="auto_score",
                  help="Runs the LLM judge after each answer (adds ~2–5 s, after the answer is shown).")
        st.toggle("Show metrics", value=True, key="show_metrics")
        st.toggle("Show sources", value=True, key="show_sources")
        st.caption(f"API: `{API_URL}`")


# ================================================================== CHAT
def render_extras(m, panel_slot=None):
    if m.get("rewritten"):
        st.caption(f"🔎 Searched for: *{m['rewritten']}*")
    if m.get("latency_ms") and st.session_state.get("show_metrics", True):
        html_ = metrics_panel(m["latency_ms"], m.get("scores"))
        (panel_slot or st).markdown(html_, unsafe_allow_html=True)
    if m.get("sources") and st.session_state.get("show_sources", True):
        with st.expander(f"📚 Sources ({len(m['sources'])})"):
            for s in m["sources"]:
                st.markdown(f"**{s['file']}** · page {s['page']}")
                if s.get("snippet"):
                    st.caption(s["snippet"])


def render_message(m):
    if m["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown('<span class="user-msg"></span>', unsafe_allow_html=True)
            st.markdown(m["content"])
    else:
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            st.markdown('<span class="bot-msg"></span>', unsafe_allow_html=True)
            # Allow line breaks inside generated Markdown tables.
            st.markdown(safe_answer_markdown(m["content"]), unsafe_allow_html=True)
            render_extras(m)


def handle_prompt(prompt, chat):
    history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"] if not m.get("error")][-6:]
    user_msg = {"role": "user", "content": prompt}
    chat["messages"].append(user_msg)
    if chat["title"] == "New chat":
        chat["title"] = prompt[:40]
    render_message(user_msg)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        st.markdown('<span class="bot-msg"></span>', unsafe_allow_html=True)
        with st.spinner("Searching your travel guides…"):
            r = api("POST", "/ask", timeout=180, json={"question": prompt, "history": history})

        if r is None:
            msg = {"role": "assistant", "error": True,
                   "content": f"⚠️ I can't reach the backend at `{API_URL}`. Is `uvicorn` running?"}
        elif r.status_code != 200:
            msg = {"role": "assistant", "error": True, "content": f"⚠️ Backend error: {r.text[:300]}"}
        else:
            d = r.json()
            msg = {"role": "assistant", "content": d["answer"], "sources": d["sources"],
                   "latency_ms": d["latency_ms"], "rewritten": d.get("rewritten_question")}

        st.write_stream(stream_text(msg["content"]))

        if not msg.get("error"):
            if msg.get("rewritten"):
                st.caption(f"🔎 Searched for: *{msg['rewritten']}*")
            show_metrics = st.session_state.get("show_metrics", True)
            slot = st.empty()
            auto = st.session_state.get("auto_score", True)
            if show_metrics:
                slot.markdown(metrics_panel(msg["latency_ms"], scoring=auto), unsafe_allow_html=True)
            if auto:
                s = api("POST", "/score", timeout=120, json={"trace_id": d["trace_id"]})
                if s is not None and s.status_code == 200:
                    msg["scores"] = s.json()
                if show_metrics:
                    slot.markdown(metrics_panel(msg["latency_ms"], msg.get("scores")), unsafe_allow_html=True)
            if msg.get("sources") and st.session_state.get("show_sources", True):
                with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                    for s_ in msg["sources"]:
                        st.markdown(f"**{s_['file']}** · page {s_['page']}")
                        st.caption(s_.get("snippet", ""))

    chat["messages"].append(msg)
    st.rerun()      # refresh sidebar title + session stats


def destination_banner(slug):
    m = ITEMS.get(slug)
    if not m:
        return
    chips = "".join(f"<i>{c}</i>" for c in m["chips"])
    st.markdown(
        f'<div class="dbanner" style="--rgb:{m["rgb"]}"><div class="e">{m["emoji"]}</div>'
        f'<div class="t"><small>Now exploring · {m["region"]}</small><b>{m["name"]}</b><span>{m["tag"]}</span></div>'
        f'<div class="c">{chips}</div></div>', unsafe_allow_html=True)


def destination_grid():
    st.markdown('<div class="dest-head"><h2>Pick a <span>destination</span></h2>'
                f'<p>{len(ITEMS)} guides · tap one to start exploring</p></div>', unsafe_allow_html=True)
    entries = list(ITEMS.items())
    for start in range(0, len(entries), 4):
        cols = st.columns(4, gap="medium")
        for col, (slug, m) in zip(cols, entries[start:start + 4]):
            with col, st.container(key=f"dcard_{slug}"):
                chips = "".join(f"<span>{c}</span>" for c in m["chips"])
                st.markdown(
                    f'<div class="dc-top"><span class="dc-emoji">{m["emoji"]}</span>'
                    f'<span class="dc-region">{m["region"]}</span></div>'
                    f'<div class="dc-name">{m["name"]}</div><div class="dc-tag">{m["tag"]}</div>'
                    f'<div class="dc-chips">{chips}</div>', unsafe_allow_html=True)
                if st.button(f"Explore {m['name']}  →", key=f"dcb_{slug}"):
                    pick_destination(slug, m)


def render_chat():
    chat = st.session_state.chats[st.session_state.current]
    prompt = st.session_state.pop("pending", None)
    typed = st.chat_input("Ask about destinations, itineraries, food, visas…")
    prompt = prompt or typed

    if chat.get("dest"):
        destination_banner(chat["dest"])

    if not chat["messages"] and not prompt:
        st.markdown(
            '<div class="hero"><span class="badge"><i></i>Grounded in your travel guides</span>'
            '<h1>Where to <span>next?</span></h1>'
            '<p>Ask about destinations, itineraries, food, transport and travel tips. '
            'Every answer is retrieved from your PDFs, reranked, and quality-scored live.</p>'
            '<div class="pills"><span>🔎 Hybrid search</span><span>🎯 Cross-encoder reranking</span>'
            '<span>📊 Live precision · recall · latency</span></div>'
            f'<div class="hero-stats"><div><b>{len(ITEMS)}</b><small>Destinations</small></div>'
            '<div><b>100%</b><small>Cited sources</small></div>'
            '<div><b>Live</b><small>Quality scores</small></div></div></div>', unsafe_allow_html=True)
        destination_grid()
        st.markdown('<div class="dest-head"><h2 style="font-size:1.1rem">Or try a question</h2></div>',
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for i, text in enumerate(SUGGESTIONS):
            if cols[i % 2].button(text, key=f"sug_{i}"):
                st.session_state.pending = text.split("  ", 1)[1]
                st.rerun()

    for m in chat["messages"]:
        render_message(m)
    if prompt:
        handle_prompt(prompt, chat)


# ================================================================== run
render_chat()
