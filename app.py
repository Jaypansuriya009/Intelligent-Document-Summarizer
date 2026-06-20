import re
import streamlit as st
from transformers import pipeline
import PyPDF2
from collections import Counter
import math

# -------------------------------
# 🧠 Load summarization model
# -------------------------------
@st.cache_resource
def load_summarizer(model_name: str = "facebook/bart-large-cnn"):
    try:
        summarizer = pipeline("summarization", model=model_name)
        return summarizer
    except Exception as e:
        st.error(f"Error loading summarization model: {e}")
        return None


# -------------------------------
# 📄 Extract text from PDF
# -------------------------------
def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


# -------------------------------
# ⚙️ Summarization Logic (model)
# -------------------------------
def summarize_text_model(text, summarizer, max_chunk_length=1000, max_length=150, min_length=30):
    """Chunk text and summarize each chunk with the transformer model, then join."""
    if not summarizer:
        return "Summarizer model not available."

    # split into sentence-like chunks to avoid breaking
    sentences = re.split(r'(?<=[\.\?\!\n])\s+', text)
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) <= max_chunk_length:
            current += s + " "
        else:
            if current.strip():
                chunks.append(current.strip())
            current = s + " "
    if current.strip():
        chunks.append(current.strip())

    summaries = []
    for chunk in chunks:
        try:
            out = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)
            if isinstance(out, list) and len(out) > 0 and "summary_text" in out[0]:
                summaries.append(out[0]["summary_text"].strip())
            else:
                summaries.append(chunk[:max_length].strip() + "...")
        except Exception:
            summaries.append(chunk[:max_length].strip() + "...")
    final_summary = " ".join(summaries)
    return final_summary


# -------------------------------
# 🔎 Math detection & summarization
# -------------------------------
def is_math_solution(text: str) -> bool:
    lower = text.lower()
    steps_found = len(re.findall(r'\bstep\s*\d+\b', lower))
    formula_like = len(re.findall(r'([A-Za-z0-9\)\]]+\s*=\s*[-+/*\^0-9A-Za-z\(\)\.\s]+)', text))
    math_keywords = any(k in lower for k in ["therefore", "hence", "thus", "substitute", "differentiat", "integrat", "solve for", "dy/dx", "∫", "sin", "cos", "tan"])
    return steps_found >= 2 or (formula_like >= 1 and math_keywords)


def summarize_math_solution(text: str, top_k_steps: int = 3) -> str:
    """Structured summary for math solutions: method, formulas, key steps, final answer."""
    summary_lines = []
    lower = text.lower()

    method = "Unknown"
    if any(w in lower for w in ["differentiat", "derivative", "dy/dx"]):
        method = "Differentiation"
    elif any(w in lower for w in ["integrat", "integration", "∫"]):
        method = "Integration"
    elif any(w in lower for w in ["substitut", "substitute", "replace"]):
        method = "Substitution"
    elif "laplace" in lower:
        method = "Laplace Transform / Operational Method"
    elif "fourier" in lower:
        method = "Fourier Method"
    elif "gauss" in lower or "gaussian" in lower:
        method = "Gaussian Elimination / Linear Algebra Method"

    summary_lines.append(f"Method: {method}")

    formulas = re.findall(r'([A-Za-z0-9\)\]]+\s*=\s*[-+/*\^0-9A-Za-z\(\)\.\s]+)', text)
    clean_formulas = []
    seen = set()
    for f in formulas:
        f_s = " ".join(f.split())
        if f_s not in seen:
            clean_formulas.append(f_s)
            seen.add(f_s)
        if len(clean_formulas) >= 5:
            break
    if clean_formulas:
        summary_lines.append("Key Formula(s): " + "; ".join(clean_formulas[:3]))

    steps = re.findall(r'(Step\s*\d+[:\.\)]\s*(?:.|\n)*?)(?=Step\s*\d+[:\.\)]|\Z)', text, flags=re.I)
    if not steps:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        numbered = [ln for ln in lines if re.match(r'^\d+[\.\)]\s+', ln)]
        if numbered:
            steps = numbered

    if steps:
        short_steps = []
        for s in steps[: top_k_steps]:
            s_clean = " ".join(s.strip().split())
            short_steps.append(s_clean[:200] + ("..." if len(s_clean) > 200 else ""))
        summary_lines.append("Key Step(s): " + " | ".join(short_steps))
    else:
        sentences = re.split(r'(?<=[\.\?\!])\s+', text)
        candidates = [s for s in sentences if len(s.strip()) > 20 and any(w in s.lower() for w in ["substitute", "solve", "differentiate", "integrate", "then", "thus", "hence"])]
        if candidates:
            summary_lines.append("Key Step(s): " + " | ".join(candidates[:top_k_steps]))

    final_answer = ""
    fa_match = re.search(r'(final answer|final result|answer)\s*[:\-]\s*([^\n\.]+)', text, flags=re.I)
    if fa_match:
        final_answer = fa_match.group(2).strip()
    else:
        hence = re.search(r'(hence|therefore|thus)\b[^\n\.]*([A-Za-z0-9\.\-\+\*/\^\(\) ]{1,80})', text, flags=re.I)
        if hence:
            final_answer = hence.group(0).strip()
        else:
            num_exprs = re.findall(r'([A-Za-z0-9\(\)\.\-\+\*/\^ ]{1,40}\=\s*[A-Za-z0-9\(\)\.\-+*/^ ]{1,40})', text)
            if num_exprs:
                final_answer = num_exprs[-1].strip()

    if final_answer:
        summary_lines.append(f"Final Answer: {final_answer}")
    else:
        summary_lines.append("Final Answer: Not found (please check the solution content)")

    return "\n".join(summary_lines)


# -------------------------------
# ✂️ Extractive length-control helpers
# -------------------------------
_stopwords = {
    # short stopword list to avoid extra dependency
    "the","is","in","and","to","of","a","an","for","on","with","by","that","this","are","be","as","it","from","at","or"
}

def _tokenize_words(text):
    text = re.sub(r'[^A-Za-z0-9\-\']+', ' ', text)
    return [w.lower() for w in text.split() if w.strip()]

def rank_sentences_by_freq(sentences):
    # simple TF scoring (un-normalized)
    words = []
    for s in sentences:
        words.extend([w for w in _tokenize_words(s) if w not in _stopwords])
    freq = Counter(words)
    scores = []
    for i, s in enumerate(sentences):
        s_words = [w for w in _tokenize_words(s) if w not in _stopwords]
        score = sum(freq.get(w, 0) for w in s_words)
        scores.append((i, score, s))
    return scores  # list of (index, score, sentence)


def extractive_summary_by_lines(text: str, n_lines: int) -> str:
    # split to sentences
    sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', text) if s.strip()]
    if not sentences:
        return text.strip()

    scores = rank_sentences_by_freq(sentences)
    # pick top n_lines by score
    scores_sorted = sorted(scores, key=lambda x: x[1], reverse=True)
    top = scores_sorted[:min(n_lines, len(scores_sorted))]
    # sort by original index to preserve document order
    top_sorted = sorted(top, key=lambda x: x[0])
    lines = [t[2] for t in top_sorted]
    return "\n".join(lines)


def extractive_summary_by_paragraphs(text: str, n_paragraphs: int) -> str:
    sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', text) if s.strip()]
    if not sentences:
        return text.strip()

    # Determine a pool size: we take top (n_paragraphs * 3) important sentences
    pool_size = max(1, min(len(sentences), n_paragraphs * 3))
    scores = rank_sentences_by_freq(sentences)
    scores_sorted = sorted(scores, key=lambda x: x[1], reverse=True)
    top_pool = scores_sorted[:pool_size]
    # sort pool by original index
    top_pool_sorted = sorted(top_pool, key=lambda x: x[0])
    # distribute into n_paragraphs as evenly as possible by original order
    per_par = math.ceil(len(top_pool_sorted) / n_paragraphs)
    paras = []
    for i in range(0, len(top_pool_sorted), per_par):
        group = top_pool_sorted[i:i+per_par]
        paras.append(" ".join([g[2] for g in group]))
    # If we produced fewer paragraphs than requested (rare), pad using next best sentences
    while len(paras) < n_paragraphs and len(sentences) > 0:
        paras.append(sentences[-1])
    # Limit paragraphs to requested count
    paras = paras[:n_paragraphs]
    return "\n\n".join(paras)


def adjust_summary_length_improved(summary_text: str, mode: str, limit: int, original_text: str = None) -> str:
    """
    Improved adjuster:
    - Operates extractively on the *summary_text* (preferred) to pick top sentences/paragraphs.
    - If summary_text is too short, falls back to operating on original_text.
    """
    base = summary_text if summary_text and len(summary_text.split()) > 30 else (original_text or summary_text)
    if mode == "By Lines":
        return extractive_summary_by_lines(base, limit)
    else:
        return extractive_summary_by_paragraphs(base, limit)


# -------------------------------
# 🎨 Streamlit UI
# -------------------------------
def main():
    st.set_page_config(page_title="🧠 Intelligent Document Summarizer", layout="wide")

    st.title("🧠 Intelligent Document Summarizer")
    st.write("Summarize long PDFs or text files into concise summaries using AI.")

    st.info("Model: facebook/bart-large-cnn (HuggingFace). For faster runs use a smaller model (t5-small or distilbart).")

    uploaded_file = st.file_uploader("📤 Upload a PDF or Text file", type=["pdf", "txt"])

    # Summarization mode controls
    st.sidebar.header("Summary Controls")
    mode = st.sidebar.radio("Select summarization type:", ["By Lines", "By Paragraphs"])
    if mode == "By Lines":
        limit = st.sidebar.number_input("Number of lines for summary:", min_value=1, max_value=50, value=5)
    else:
        limit = st.sidebar.number_input("Number of paragraphs for summary:", min_value=1, max_value=10, value=2)

    # Math options
    st.sidebar.markdown("---")
    math_auto = st.sidebar.checkbox("Auto-detect math/step-by-step solutions", value=True)
    st.sidebar.caption("If detected, a math-aware concise summary (method, key formulas, final answer) will be produced.")
    st.sidebar.markdown("---")
    model_name = st.sidebar.text_input("HuggingFace model name (optional)", value="facebook/bart-large-cnn")

    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            text = extract_text_from_pdf(uploaded_file)
        else:
            try:
                text = uploaded_file.read().decode("utf-8")
            except Exception:
                text = uploaded_file.read().decode("latin-1")

        st.subheader("📘 Extracted Text Preview")
        st.text_area("Extracted Content (preview)", text[:2000] + ("..." if len(text) > 2000 else ""), height=240)

        summarizer = load_summarizer(model_name)

        if st.button("✨ Generate Summary"):
            with st.spinner("Generating summary... Please wait."):
                math_detected = is_math_solution(text) if math_auto else False

                if math_detected:
                    raw_summary = summarize_math_solution(text, top_k_steps=5)
                    # For math, apply line/paragraph extraction on math summary as final step
                    final_summary = adjust_summary_length_improved(raw_summary, mode, int(limit), original_text=text)
                else:
                    raw_summary = summarize_text_model(text, summarizer, max_chunk_length=1200, max_length=160, min_length=40)
                    final_summary = adjust_summary_length_improved(raw_summary, mode, int(limit), original_text=text)

                st.success("✅ Summary generated successfully!")
                st.subheader("🧾 Summary")
                st.text(final_summary)

                st.download_button(
                    label="📥 Download Summary (TXT)",
                    data=final_summary,
                    file_name="summary.txt",
                    mime="text/plain"
                )
    else:
        st.info("Upload a PDF or TXT file to start summarization.")


if __name__ == "__main__":
    main()
