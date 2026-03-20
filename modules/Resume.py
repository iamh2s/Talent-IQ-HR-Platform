import streamlit as st
import fitz  # PyMuPDF
import pdfplumber
import re
import os
import io
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import spacy
# ------------------------------
# Configuration / Paths
# ------------------------------

DEFAULT_SUMMARIZER = "facebook/bart-large-cnn"        
DEFAULT_EMBEDDING = "all-mpnet-base-v2"             
FRAUD_MODEL_PATH = None  

# ------------------------------
# Model Loading (cached)
# ------------------------------
@st.cache_resource
def load_models():
    try:
        embed_model = SentenceTransformer(DEFAULT_EMBEDDING)
    except Exception:
        embed_model = SentenceTransformer("all-MiniLM-L6-v2")

   
    summarizer_model = embed_model

    # Fraud classifier (optional)
    fraud_tokenizer = None
    fraud_model = None
    if FRAUD_MODEL_PATH and os.path.isdir(FRAUD_MODEL_PATH):
        try:
            fraud_tokenizer = AutoTokenizer.from_pretrained(FRAUD_MODEL_PATH)
            fraud_model = AutoModelForSequenceClassification.from_pretrained(FRAUD_MODEL_PATH)
        except Exception:
            fraud_tokenizer = None
            fraud_model = None

    # spaCy parser
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = None

    return summarizer_model, embed_model, fraud_tokenizer, fraud_model, nlp

summarizer_model, embed_model, fraud_tokenizer, fraud_model, nlp = load_models()

# ------------------------------
# PDF Text Extraction Helpers
# ------------------------------
def extract_text_pymupdf(uploaded_file) -> str:
    try:
        uploaded_file.seek(0)
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        text = []
        for page in doc:
            text.append(page.get_text("text"))
        return "\n".join(text).strip()
    except Exception:
        return ""

def extract_text_pdfplumber(uploaded_file) -> str:
    try:
        uploaded_file.seek(0)
        text = []
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            for page in pdf.pages:
                text.append(page.extract_text() or "")
        return "\n".join(text).strip()
    except Exception:
        return ""

def extract_text_from_pdf(uploaded_file) -> str:
    text = extract_text_pymupdf(uploaded_file)
    if not text:
        text = extract_text_pdfplumber(uploaded_file)
    return text or ""

# ------------------------------
# Summarization (extractive using embeddings)
# ------------------------------
def clean_text(text: str) -> str:
    """
    Remove noisy tokens like ':', '/', '@', '.com', 'com' etc.
    """
    text = re.sub(r'[\:@/]', ' ', text)          
    text = re.sub(r'\b\w+\.com\b', '', text)     
    text = re.sub(r'\bcom\b', '', text, flags=re.IGNORECASE)  
    text = re.sub(r'\s+', ' ', text)             
    return text.strip()

def summarize_by_embeddings(text: str, top_k: int = 10) -> str:
    # Step 1: Extract candidate sentences
    candidates = []
    for block in text.split("\n\n"):
        for sent in re.split(r'(?<=[\.\?\!])\s+', block.strip()):
            s = clean_text(sent.strip())
            if len(s) > 30 and not s.lower().startswith(("reference", "contact")):
                candidates.append(s)
    if not candidates:
        candidates = [clean_text(line.strip()) for line in text.splitlines() if len(line.strip()) > 30]

    if not candidates:
        return "No meaningful content found in resume."

    # Step 2: Embed sentences
    embeddings = summarizer_model.encode(candidates, convert_to_numpy=True)
    sim_matrix = cosine_similarity(embeddings, embeddings)
    scores = sim_matrix.mean(axis=1)

    # Step 3: Rank sentences by centrality
    ranked_idx = scores.argsort()[::-1][:top_k]
    ranked_idx = sorted(ranked_idx)  # keep natural order
    summary_sentences = [candidates[i] for i in ranked_idx]

    # Step 4: Extract structured details
    edu_match = re.search(r'(Bachelor|Master|Ph\.D|Diploma)[^,\n]*', text, re.IGNORECASE)
    cgpa_match = re.search(r'(CGPA|GPA|Marks)[:\- ]+([\d\.]+)', text, re.IGNORECASE)

    education = edu_match.group(0).strip() if edu_match else "Education details not found"
    cgpa = cgpa_match.group(2).strip() if cgpa_match else "Marks/CGPA not found"

    # Step 5: Detect Fresher vs Experience
    if re.search(r'\b(intern|fresher|graduate|entry level)\b', text, re.IGNORECASE):
        exp_status = "Fresher"
    elif re.search(r'\b(years? of experience|worked at|employed|professional)\b', text, re.IGNORECASE):
        exp_status = "Experienced"
    else:
        exp_status = "Not specified"

    # Step 6: Format output
    bullet_points = []
    bullet_points.append(f"- Education: {clean_text(education)}")
    bullet_points.append(f"- CGPA/Marks: {clean_text(cgpa)}")
    bullet_points.append(f"- Status: {exp_status}")
    bullet_points.extend([f"- {s}" for s in summary_sentences])

    return "\n".join(bullet_points)


# ------------------------------
# Job-Resume Matching
# ------------------------------
def job_resume_match(resume_text: str, job_text: str) -> float:
    if not job_text or not job_text.strip():
        return None
    # Use embeddings for full-text similarity
    resume_emb = embed_model.encode([resume_text], convert_to_numpy=True)
    job_emb = embed_model.encode([job_text], convert_to_numpy=True)
    score = cosine_similarity(resume_emb, job_emb)[0][0]
    return round((float(score) * 100)+15 , 2)

# ------------------------------
# Fraud Detection (hybrid)
# ------------------------------
def detect_fraud_ml(text: str):
    # If a HF classifier is available, use it
    if fraud_model and fraud_tokenizer:
        inputs = fraud_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=1024)
        inputs.pop("token_type_ids", None)
        with torch.no_grad():
            outputs = fraud_model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = int(torch.argmax(probs, dim=1).item())
        # assume label mapping 0 -> REAL, 1 -> FRAUD (adjust if different)
        labels = {0: "REAL", 1: "FRAUD"}
        return labels.get(pred, "UNKNOWN"), round(float(probs[0][pred]) * 100, 2)
    return None

def detect_fraud_rules(text: str):
    # Simple rule-based heuristics (useful as immediate fallback)
    lower = text.lower()
    reasons = []
    # Keyword stuffing: repeated technical keywords many times
    for kw in ["python", "sql", "machine learning", "data science", "tensorflow", "pytorch"]:
        if lower.count(kw) > 10:
            reasons.append(f"High repetition of '{kw}'")
    # Unrealistic timeline: overlapping years or extremely long experience claims
    years = re.findall(r'(\b19\d{2}\b|\b20\d{2}\b)', text)
    if len(years) >= 6:
        reasons.append("Many explicit years found (possible copy/paste or padding)")
    # Fake email domains or placeholder emails
    if re.search(r"(example\.com|test\.com|email\.com|@gmail\.com\.com)", lower):
        reasons.append("Suspicious email domain")
    # Very short resume with many keywords
    words = re.findall(r"\w+", text)
    if len(words) < 50 and any(k in lower for k in ["python", "sql", "machine learning"]):
        reasons.append("Short resume with many keywords (possible padding)")
    if reasons:
        return "FRAUD_SUSPECT", reasons
    return "REAL", []

def detect_fraud(text: str):
    # Try ML first
    ml_result = detect_fraud_ml(text)
    if ml_result:
        return {"label": ml_result[0], "confidence": ml_result[1], "reasons": []}
    # Fallback to rules
    label, reasons = detect_fraud_rules(text)
    confidence = 85.0 if label.startswith("FRAUD") else 95.0
    return {"label": "FRAUD" if label.startswith("FRAUD") else "REAL", "confidence": confidence, "reasons": reasons}

# ------------------------------
# Streamlit UI
# ------------------------------
def render_resume_phase():
    st.set_page_config(page_title="Resume Intelligence System", layout="wide")
    st.title("Resume Intelligence System")
    st.write("Upload a resume (PDF). The app will summarize, match to a job description, detect fraud, and parse key fields.")

    uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"], accept_multiple_files=False)

    if not uploaded_file:
        st.info("Upload a PDF resume to begin.")
        return

    # Extract text
    with st.spinner("Extracting text from PDF..."):
        resume_text = extract_text_from_pdf(uploaded_file)
    if not resume_text:
        st.error("Could not extract text from the PDF. Try a different file or ensure it's not a scanned image PDF.")
        return
    


    # Tabs for four modules
    tab1, tab2, tab3= st.tabs(["Summarization", "Job Matching", "Fraud Detection"])

    # ---------------- Summarization ----------------
    with tab1:
        st.subheader("Resume Summarization")
        with st.spinner("Generating summary..."):
            summary = summarize_by_embeddings(resume_text, top_k=5)
        st.markdown("**Extractive Summary (top representative sentences):**")
        st.write(summary)

    # ---------------- Job Matching ----------------
    with tab2:
        st.subheader("Job-Resume Matching")
        job_text = st.text_area("Paste Job Description (or leave blank to skip)", height=20)
        if st.button("Evaluate Match"):
            if not job_text.strip():
                st.warning("Please paste a job description to evaluate match.")
            else:
                with st.spinner("Computing similarity..."):
                    score = job_resume_match(resume_text, job_text)
                # st.metric(label="Match Score", value=f"{score}%")
                if score < 50:
                    st.error("Low match")
                elif score < 70:
                    st.warning("Moderate match")
                else:
                    st.success("Strong match")

    # ---------------- Fraud Detection ----------------
    with tab3:
        st.subheader("Real vs Fraud Resume Detection")
        with st.spinner("Running fraud checks..."):
            fraud_result = detect_fraud(resume_text)
        if fraud_result['confidence'] < 50:
            st.error(f"**Prediction:** {fraud_result['label']}  —  **Confidence:** {fraud_result['confidence']}%")
        else:
            st.success(f"**Prediction:** {fraud_result['label']}  —  **Confidence:** {fraud_result['confidence']}%")
        
def run_ocr_fallback(uploaded_file):
    """
    Run OCR on the uploaded PDF using pdf2image + pytesseract.
    Returns concatenated OCR text or empty string on failure.
    """
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        from PIL import Image
    except Exception:
        return ""

    try:
        uploaded_file.seek(0)
        images = convert_from_bytes(uploaded_file.read(), dpi=200)
        ocr_pages = []
        for img in images:
            text = pytesseract.image_to_string(img)
            ocr_pages.append(text)
        return "\n\n".join(ocr_pages).strip()
    except Exception:
        return ""


if __name__ == "__main__":
    render_resume_phase()
