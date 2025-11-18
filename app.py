from dotenv import load_dotenv
load_dotenv()

import re
import time
import html
import streamlit as st
import PyPDF2
from graphviz import Digraph
from collections import Counter, defaultdict

# Optional LLM provider (Gemini)
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

# ----------------------------
# Streamlit page config
# ----------------------------
st.set_page_config(page_title="📚 AI PDF Summarizer Agent", layout="wide")

# ----------------------------
# Theme toggle (UNCHANGED)
# ----------------------------
theme = st.sidebar.radio("Theme", ["Light", "Dark"])
if theme == "Dark":
    st.markdown("""
        <style>
        .stApp { background-color: #111; color: #fff; }
        .stTextInput > div > div > input, textarea { background-color:#222; color:#fff; }
        .stButton button { background-color:#333; color:#fff; border-radius:8px; }
        .stMarkdown, .stTextArea, .stRadio { font-size: 16px; }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
        .stApp { background-color: #fff; color: #000; }
        .stTextInput > div > div > input, textarea { background-color:#f7f7f7; color:#000; }
        .stButton button { background-color:#eaeaea; color:#000; border-radius:8px; }
        .stMarkdown, .stTextArea, .stRadio { font-size: 16px; }
        </style>
    """, unsafe_allow_html=True)

# ----------------------------
# Utility functions (UNCHANGED)
# ----------------------------
def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(\r?\n){2,}", "\n\n", text)
    return text.strip()

def extract_pdf_text(uploaded_file) -> str:
    # Extract entire PDF text (all pages) and normalize
    reader = PyPDF2.PdfReader(uploaded_file)
    parts = []
    for p, page in enumerate(reader.pages):
        try:
            t = page.extract_text()
            if t:
                parts.append(t)
        except Exception:
            continue
    full = "\n".join(parts)
    return normalize_whitespace(full)

def split_into_sections(text: str) -> list:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    heads = []
    for ln in lines:
        if (ln.istitle() and 3 < len(ln) < 80) or any(k in ln.lower() for k in [
            "abstract", "introduction", "methodology", "methods",
            "results", "discussion", "conclusion", "references"
        ]):
            heads.append(ln)
        if len(heads) >= 12:
            break
    if not heads:
        # fallback: create headings by chunking every N lines
        heads = []
        chunk_size = max(1, len(lines)//5)
        for i in range(0, len(lines), chunk_size):
            heads.append(lines[i][:60])
            if len(heads) >= 12:
                break
    return heads

def build_mindmap_visual_from_hierarchy(hierarchy):
    # hierarchy: dict {main: [sub1, sub2...], ...} or list of top nodes
    dot = Digraph(comment="PDF Mindmap")
    dot.graph_attr.update({"rankdir": "LR", "dpi": "85", "nodesep": "0.3", "ranksep": "0.5"})
    dot.node("PDF", "PDF Overview", shape="ellipse", fontsize="11")
    if isinstance(hierarchy, dict):
        for main, subs in hierarchy.items():
            mid = f"node_{abs(hash(main))}"
            dot.node(mid, main, fontsize="10", shape="box")
            dot.edge("PDF", mid)
            for sub in subs:
                sid = f"node_{abs(hash(main+sub))}"
                dot.node(sid, sub, fontsize="9", shape="note")
                dot.edge(mid, sid)
    else:
        for item in hierarchy:
            nid = f"node_{abs(hash(item))}"
            dot.node(nid, item, fontsize="10", shape="box")
            dot.edge("PDF", nid)
    st.graphviz_chart(dot, use_container_width=True)

# ----------------------------
# LLM helpers (Gemini) - only used if key present
# ----------------------------
def gemini_configure_if_present():
    # configure gemini if key present in st.secrets and genai installed
    if GEMINI_AVAILABLE and "GEMINI_API_KEY" in st.secrets:
        try:
            genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
            return True
        except Exception:
            return False
    return False

def gemini_generate(prompt: str, max_output_tokens: int = 512, temperature: float = 0.0):
    # safe wrapper: returns text or raises
    # uses genai.GenerativeModel("gemini-2.0-flash").generate_content if available
    if not GEMINI_AVAILABLE:
        raise RuntimeError("Gemini package not installed")
    model = genai.GenerativeModel("gemini-2.0-flash")
    # Use generate_content or generate depending on genai version
    try:
        resp = model.generate_content(prompt)
        # response object varies; prefer .text or .content
        if hasattr(resp, "text"):
            return resp.text
        if isinstance(resp, dict) and "candidates" in resp:
            # older style
            return resp["candidates"][0].get("content", "")
        if hasattr(resp, "candidates") and resp.candidates:
            return resp.candidates[0].content
        return str(resp)
    except Exception as e:
        # try alternative call signatures
        try:
            resp = model.generate(prompt=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
            if hasattr(resp, "text"):
                return resp.text
            return str(resp)
        except Exception as e2:
            raise

# ----------------------------
# Improved Summarizer (abstractive if Gemini available, else extractive)
# ----------------------------
def summarize_text(text: str) -> str:
    text = text.strip()
    if not text:
        return "No text to summarize."

    # Prefer LLM summary if GEMINI available and configured
    if gemini_configure_if_present():
        prompt = (
            "You are an expert summarizer. Read the document text below and produce a short, human-friendly, "
            "abstractive summary in natural language (approx 6-10 sentences). Use simple language and preserve facts."
            "\n\nDOCUMENT:\n" + text[:60000]  # cap to avoid oversize
            + "\n\nReturn the summary only."
        )
        try:
            out = gemini_generate(prompt, max_output_tokens=600, temperature=0.1)
            return out.strip()
        except Exception:
            # fallback to extractive below
            pass

    # Extractive fallback: frequency-based sentence scoring
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) <= 6:
        return " ".join([s.strip() for s in sentences if s.strip()])  # short doc -> return as is

    # build word frequency (simple stopword list)
    stopwords = set([
        "the","and","is","in","to","of","a","for","with","that","on","as","are","by","an","be","this","it","from","or","we","which"
    ])
    words = re.findall(r"\w+", text.lower())
    freq = Counter(w for w in words if w not in stopwords and len(w) > 2)

    # score sentences by sum of frequent word scores, normalized by length
    scored = []
    for s in sentences:
        s_words = re.findall(r"\w+", s.lower())
        score = sum(freq.get(w,0) for w in s_words)
        if len(s_words) > 0:
            score = score / (len(s_words) ** 0.5)
        scored.append((score, s.strip()))

    # pick top 8 sentences keeping original order
    top = sorted(scored, key=lambda x: x[0], reverse=True)[:8]
    top_texts = [t for _, t in top]
    # preserve original ordering
    ordered = [s for s in sentences if s.strip() and s.strip() in top_texts]
    summary = " ".join(ordered[:8])
    # make concise: truncate to ~800 chars
    return summary.strip()[:1200]

# ----------------------------
# Improved MCQ generation (LLM if available, else heuristic)
# ----------------------------
def generate_mcqs(text: str, n: int = 5) -> str:
    text = text.strip()
    if not text:
        return "Please upload a PDF first."

    # LLM path
    if gemini_configure_if_present():
        prompt = (
            f"You are an exam question generator. From the document below, generate {n} high-quality multiple-choice questions. "
            "For each question provide: Question, options labeled A) B) C) D), and a single-line explanation and the correct option letter. "
            "Use strictly facts present in the document; do not invent facts. Format as:\nQ1. ...\nA) ...\nB) ...\nC) ...\nD) ...\nAnswer: B\nExplanation: ...\n\nDOCUMENT:\n"
            + text[:60000]
        )
        try:
            out = gemini_generate(prompt, max_output_tokens=800, temperature=0.2)
            return out.strip()
        except Exception:
            pass

    # Heuristic fallback:
    # 1) take top N informative sentences (by the same freq scoring)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    words = re.findall(r"\w+", text.lower())
    stopwords = set(["the","and","is","in","to","of","a","for","with","that","on","as","are","by","an","be","this","it","from","or","we","which"])
    freq = Counter(w for w in words if w not in stopwords and len(w) > 3)

    scored = []
    for s in sentences:
        s_words = re.findall(r"\w+", s.lower())
        score = sum(freq.get(w,0) for w in s_words)
        scored.append((score, s.strip()))
    top_sentences = [s for _, s in sorted(scored, key=lambda x: x[0], reverse=True)[:n*2]]

    mcqs = []
    used_questions = 0
    for idx, sent in enumerate(top_sentences):
        if used_questions >= n:
            break
        # pick a keyword (longest non-stopword)
        words_in_sent = [w for w in re.findall(r"\w+", sent) if w.lower() not in stopwords]
        if not words_in_sent:
            continue
        keyword = sorted(words_in_sent, key=lambda w: len(w), reverse=True)[0]
        keyword_clean = keyword.strip().strip(".,;:\"'()[]")

        # Build question by asking about this keyword
        question = f"What does the document say about **{keyword_clean}**?"
        # correct option: short excerpt from sentence
        correct = (sent[:120] + "...").strip()
        # generate 3 distractors heuristically from other sentences or generic options
        distractors = []
        # try sample other sentences
        for other in top_sentences:
            if other != sent and len(distractors) < 3:
                d = other[:100].strip()
                if d and d not in distractors and d != correct:
                    distractors.append(d)
        # if not enough, add generic distractors
        while len(distractors) < 3:
            distractors.append("Not mentioned in the document")
        # shuffle options but keep track of correct letter
        options = [correct] + distractors[:3]
        # deterministic shuffle to keep stable (rotate by idx)
        options = options[idx%4:] + options[:idx%4]
        correct_letter = ["A","B","C","D"][options.index(correct)]
        # format MCQ
        qtext = f"Q{used_questions+1}. {question}\nA) {options[0]}\nB) {options[1]}\nC) {options[2]}\nD) {options[3]}\nAnswer: {correct_letter}"
        mcqs.append(qtext)
        used_questions += 1

    return "\n\n".join(mcqs) if mcqs else "Not enough content to generate MCQs."

# ----------------------------
# Improved QA (LLM if available, else simple retrieval + extract)
# ----------------------------
def answer_question(question: str, text: str) -> str:
    question = question.strip()
    if not question:
        return "Please enter a question."
    if not text.strip():
        return "Please upload a PDF first."

    # LLM path
    if gemini_configure_if_present():
        prompt = (
            "You are an assistant that answers user questions using ONLY the provided document. "
            "If the answer is not in the document, reply exactly: Information not found in PDF.\n\n"
            "DOCUMENT:\n" + text[:60000] + "\n\nQUESTION: " + question + "\n\nAnswer concisely."
        )
        try:
            out = gemini_generate(prompt, max_output_tokens=400, temperature=0.0)
            return out.strip()
        except Exception:
            pass

    # Fallback retrieval: find best matching sentences by keyword overlap
    q_words = [w.lower() for w in re.findall(r"\w+", question) if len(w) > 2]
    lines = [ln for ln in text.split("\n") if ln.strip()]
    scored = []
    for ln in lines:
        ln_words = [w.lower() for w in re.findall(r"\w+", ln)]
        overlap = sum(1 for w in q_words if w in ln_words)
        if overlap > 0:
            scored.append((overlap, len(ln), ln))
    if scored:
        # prefer higher overlap then longer
        best = sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)[0][2]
        return f"From the document: {best}"
    return "Information not found in PDF."

# ----------------------------
# Improved Mindmap (LLM preferred, else section-based)
# ----------------------------
def generate_mindmap(text: str):
    text = text.strip()
    if not text:
        return "Upload PDF first."

    if gemini_configure_if_present():
        prompt = (
            "Create a hierarchical mindmap for the document. Output only a plain-text hierarchy using '-' for nodes and two spaces for indentation.\n"
            "Example:\n- Main Topic\n  - Subtopic\n    - Key point\n\nDOCUMENT:\n" + text[:60000]
        )
        try:
            out = gemini_generate(prompt, max_output_tokens=600, temperature=0.1)
            return out.strip()
        except Exception:
            pass

    # Fallback: section-based mindmap
    sections = split_into_sections(text)
    hierarchy = {}
    for sec in sections[:8]:
        # find a few lines after the heading to serve as subpoints
        pattern = re.compile(re.escape(sec), re.IGNORECASE)
        parts = text.split("\n")
        # find index of first match
        idx = next((i for i,l in enumerate(parts) if pattern.search(l)), None)
        subpoints = []
        if idx is not None:
            for j in range(idx+1, min(idx+6, len(parts))):
                s = parts[j].strip()
                if s and len(s) < 120:
                    subpoints.append(s[:80])
        hierarchy[sec] = subpoints[:6]
    return hierarchy

# ----------------------------
# UI (UNCHANGED)
# ----------------------------
st.title("📚 AI PDF Summarizer Agent")

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "mcqs" not in st.session_state:
    st.session_state.mcqs = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Show whether Gemini will be used
_use_gem = False
if GEMINI_AVAILABLE and "GEMINI_API_KEY" in st.secrets:
    configured = gemini_configure_if_present()
    if configured:
        _use_gem = True
        st.caption("high-quality summaries & MCQs.")
    else:
        st.caption("Gemini package found but configuration failed; using fallback algorithms.")
else:
    st.caption("Gemini not available — using local fallback algorithms (may be less fluent).")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with st.spinner("Extracting text..."):
        st.session_state.pdf_text = extract_pdf_text(uploaded_file)
    st.success("✅ PDF uploaded and text extracted!")

    with st.spinner("Creating summary..."):
        st.session_state.summary = summarize_text(st.session_state.pdf_text)

# Tabs
tabs = st.tabs(["📄 Summary", "💬 Q&A", "📝 MCQs", "🧠 Mindmap"])

with tabs[0]:
    st.markdown("### 📄 Summary")
    if st.session_state.summary:
        st.write(st.session_state.summary)
    else:
        st.info("Upload a PDF to generate the summary.")
    with st.expander("🔍 Show raw extracted text"):
        st.text_area("Raw text", st.session_state.pdf_text or "", height=240)

with tabs[1]:
    st.markdown("### 💬 Ask a question")
    query = st.text_input("Your question")
    if st.button("Ask"):
        with st.spinner("Answering..."):
            answer = answer_question(query, st.session_state.pdf_text)
        st.session_state.chat_history.append((query, answer))
    for q, a in st.session_state.chat_history:
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Agent:** {a}")

with tabs[2]:
    st.markdown("### 📝 Generate MCQs")
    mcq_count = st.number_input("Number of MCQs", min_value=1, max_value=20, value=5, step=1)
    if st.button("Generate MCQs"):
        if not st.session_state.pdf_text:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Generating MCQs..."):
                st.session_state.mcqs = generate_mcqs(st.session_state.pdf_text, n=int(mcq_count))
            st.success("MCQs ready!")
    if st.session_state.mcqs:
        st.write(st.session_state.mcqs)

with tabs[3]:
    st.markdown("### 🧠 Mindmap")
    if st.button("Generate Mindmap"):
        if not st.session_state.pdf_text:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Rendering mindmap..."):
                mindmap_result = generate_mindmap(st.session_state.pdf_text)
                # If LLM produced plain text mindmap, display directly
                if isinstance(mindmap_result, str):
                    st.text_area("Generated mindmap (text)", value=mindmap_result, height=260)
                    # try to parse lines into nodes for visual
                    lines = [ln for ln in mindmap_result.splitlines() if ln.strip().startswith("-")]
                    if lines:
                        # build simple hierarchy and visualize
                        hierarchy = {}
                        current_main = None
                        for ln in lines:
                            lvl = (len(ln) - len(ln.lstrip("-")))  # number of leading dashes
                            content = ln.lstrip("-").strip()
                            if lvl == 1:
                                current_main = content
                                hierarchy[current_main] = []
                            elif lvl >= 2 and current_main:
                                hierarchy[current_main].append(content)
                        if hierarchy:
                            build_mindmap_visual_from_hierarchy(hierarchy)
                else:
                    # fallback: mindmap_result is dict hierarchy
                    build_mindmap_visual_from_hierarchy(mindmap_result)


