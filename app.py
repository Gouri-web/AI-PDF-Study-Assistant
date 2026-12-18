import os
import json
import re
from io import BytesIO
from typing import List, Dict

import fitz
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

load_dotenv()
st.set_page_config(page_title="AI PDF Study Assistant", page_icon="📚", layout="wide")

st.title("📚 AI PDF Study Assistant")
st.caption("Upload PDFs, ask questions, create summaries, and practise with AI-generated quizzes.")

@st.cache_resource(show_spinner="Loading the text-embedding model (first run may take a few minutes)...")
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"source": uploaded_file.name, "page": page_num, "text": text})
    return pages

def make_chunks(pages, chunk_size=1000, overlap=150):
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({
                    "source": page["source"],
                    "page": page["page"],
                    "text": piece
                })
            if start + chunk_size >= len(text):
                break
            start += chunk_size - overlap
    return chunks

def build_index(chunks, model):
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings

def retrieve(question, chunks, embeddings, model, top_k=5):
    q_embedding = model.encode([question], convert_to_numpy=True)
    scores = cosine_similarity(q_embedding, embeddings)[0]
    indices = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    return [(chunks[i], float(scores[i])) for i in indices]

def get_client():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    return genai.Client(api_key=key)


import time

def ask_gemini(client, prompt):
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )
            return (response.text or "").strip()

        except Exception as e:
            error_message = str(e)

            if "503" in error_message or "UNAVAILABLE" in error_message:
                if attempt < 2:
                    time.sleep(5)
                    continue

            raise e

def context_text(results):
    return "\n\n".join(
        f"[Source: {item['source']}, page {item['page']}]\n{item['text']}"
        for item, _ in results
    )

def safe_json(text):
    text = re.sub(r"^\s*```(?:json)?\s*", "", text.strip(), flags=re.I)
    text = re.sub(r"\s*```\s*$", "", text)
    first, last = text.find("{"), text.rfind("}")
    if first >= 0 and last > first:
        text = text[first:last+1]
    return json.loads(text)

if "pages" not in st.session_state:
    st.session_state.pages = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "questions" not in st.session_state:
    st.session_state.questions = ""

with st.sidebar:
    if st.button("Clear uploaded PDFs and chat"):
        for key in ["pages", "chunks", "embeddings", "chat", "summary", "questions"]:
            st.session_state[key] = [] if key in ["pages", "chunks", "chat"] else ("" if key in ["summary", "questions"] else None)
        st.rerun()

client = get_client()
tab_upload, tab_chat, tab_summary, tab_questions, tab_quiz, tab_history = st.tabs(
    ["📄 Upload PDFs", "💬 Ask questions", "📝 Summarize", "❓ Study questions", "🎯 MCQ quiz", "🕘 Chat history"]
)

with tab_upload:
    st.subheader("1. Upload one or more text-based PDFs")
    files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Process PDFs", type="primary", disabled=not files):
        all_pages = []
        with st.spinner("Extracting text from PDFs..."):
            for f in files:
                all_pages.extend(extract_pdf(f))
        if not all_pages:
            st.error("No selectable text was found. This project currently supports text-based PDFs, not scanned/image-only PDFs.")
        else:
            st.session_state.pages = all_pages
            st.session_state.chunks = make_chunks(all_pages)
            st.session_state.embeddings = None
            st.session_state.chat = []
            st.success(f"Extracted {len(all_pages)} pages and created {len(st.session_state.chunks)} text chunks.")


def ensure_index():
    if not st.session_state.chunks:
        st.warning("Upload and process at least one PDF first.")
        return False
    if st.session_state.embeddings is None:
        model = load_embedding_model()
        st.session_state.embeddings = build_index(st.session_state.chunks, model)
    return True

def require_client():
    if client is None:
        st.error("Gemini API key not found. Create a .env file with GEMINI_API_KEY=your_key, then restart the app.")
        return False
    return True

with tab_chat:
    st.subheader("2. Ask questions using your uploaded PDFs")
    question = st.text_input("Your question", key="chat_question", placeholder="For example: Explain the main concept in simple words.")
    if st.button("Get answer", type="primary"):
        if question.strip() and ensure_index() and require_client():
            model = load_embedding_model()
            results = retrieve(question, st.session_state.chunks, st.session_state.embeddings, model)
            prompt = f"""Answer the user's question using ONLY the PDF context below.
If the context does not contain the answer, clearly say that the uploaded PDFs do not provide enough information.
Use simple, student-friendly language. Do not invent facts.
At the end, list the source PDF and page number(s) used.

PDF CONTEXT:
{context_text(results)}

QUESTION:
{question}
"""
            try:
                with st.spinner("Searching your PDFs and generating an answer..."):
                    answer = ask_gemini(client, prompt)
                sources = sorted({(x["source"], x["page"]) for x, _ in results})
                st.session_state.chat.append({"question": question, "answer": answer, "sources": sources})
            except Exception as e:
                st.error(f"Gemini request failed: {e}")
    if st.session_state.chat:
        for item in reversed(st.session_state.chat):
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                st.write(item["answer"])
                st.caption("Retrieved references: " + "; ".join(f"{s}, page {p}" for s, p in item["sources"]))

with tab_summary:
    st.subheader("3. Generate a PDF summary")
    style = st.selectbox("Summary style", ["Quick revision notes", "Detailed summary", "Exam-focused summary"])
    if st.button("Generate summary", type="primary"):
        if ensure_index() and require_client():
            # Summarize in manageable batches to avoid sending the entire PDF at once.
            pages = st.session_state.pages
            batch_texts = []
            for i in range(0, len(pages), 5):
                batch = pages[i:i+5]
                batch_texts.append("\n\n".join(f"[{p['source']} - page {p['page']}]\n{p['text']}" for p in batch))
            try:
                partials = []
                with st.spinner("Generating summary..."):
                    for batch in batch_texts:
                        partials.append(ask_gemini(client, f"Create {style.lower()} from the following PDF text. Keep important definitions and facts. Do not add unsupported information.\n\n{batch}"))
                    if len(partials) > 1:
                        final = ask_gemini(client, "Combine these notes into one well-organized summary. Remove repetition and preserve important details:\n\n" + "\n\n".join(partials))
                    else:
                        final = partials[0]
                st.session_state.summary = final
            except Exception as e:
                st.error(f"Summary generation failed: {e}")
    if st.session_state.summary:
        st.markdown(st.session_state.summary)
        st.download_button("Download summary (.txt)", st.session_state.summary, file_name="pdf_summary.txt")

with tab_questions:
    st.subheader("4. Generate study questions")
    question_type = st.selectbox("Question type", ["Short-answer questions", "Exam-style questions", "Mixed difficulty"])
    count = st.slider("Number of questions", 5, 20, 10)
    if st.button("Generate study questions", type="primary"):
        if ensure_index() and require_client():
            source = "\n\n".join(f"[{p['source']} page {p['page']}]\n{p['text']}" for p in st.session_state.pages)
            source = source[:25000]
            try:
                with st.spinner("Creating questions..."):
                    st.session_state.questions = ask_gemini(client, f"Create {count} {question_type.lower()} based only on this PDF content. Number them and provide concise model answers after each question. Do not invent content.\n\n{source}")
            except Exception as e:
                st.error(f"Question generation failed: {e}")
    if st.session_state.questions:
        st.markdown(st.session_state.questions)
        st.download_button("Download questions (.txt)", st.session_state.questions, file_name="study_questions.txt")

with tab_quiz:
    st.subheader("5. Create an MCQ quiz")
    quiz_count = st.slider("Number of MCQs", 3, 10, 5, key="quiz_count")
    if st.button("Generate MCQ quiz", type="primary"):
        if ensure_index() and require_client():
            source = "\n\n".join(f"[{p['source']} page {p['page']}]\n{p['text']}" for p in st.session_state.pages)
            source = source[:22000]
            prompt = f"""Create exactly {quiz_count} multiple-choice questions from this PDF text.
Return ONLY valid JSON in this schema:
{{"questions":[{{"question":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A","explanation":"..."}}]}}
The answer must be A, B, C, or D. Do not invent facts.
PDF TEXT:
{source}"""
            try:
                with st.spinner("Generating quiz..."):
                    raw = ask_gemini(client, prompt)
                st.session_state.quiz = safe_json(raw).get("questions", [])
            except Exception as e:
                st.error(f"Quiz generation failed. Please try again. Details: {e}")
    if st.session_state.get("quiz"):
        with st.form("quiz_form"):
            answers = {}
            for i, q in enumerate(st.session_state.quiz):
                st.markdown(f"**{i+1}. {q['question']}**")
                opts = q.get("options", {})
                answers[i] = st.radio("Choose an answer", list(opts.keys()), format_func=lambda k, o=opts: f"{k}. {o[k]}", key=f"quiz_{i}")
            submitted = st.form_submit_button("Submit quiz")
        if submitted:
            score = 0
            for i, q in enumerate(st.session_state.quiz):
                correct = q.get("answer", "").upper()
                if answers[i] == correct:
                    score += 1
            st.success(f"Your score: {score} / {len(st.session_state.quiz)}")
            for i, q in enumerate(st.session_state.quiz):
                correct = q.get("answer", "").upper()
                st.markdown(f"**Q{i+1}: {'Correct' if answers[i] == correct else 'Incorrect'}** — Correct answer: {correct}. {q.get('explanation','')}")

with tab_history:
    st.subheader("6. Chat history (this session)")
    if st.session_state.chat:
        history_json = json.dumps(st.session_state.chat, indent=2, ensure_ascii=False)
        st.download_button("Export chat history (.json)", history_json, file_name="chat_history.json")
        for i, item in enumerate(st.session_state.chat, start=1):
            st.markdown(f"**{i}. {item['question']}**")
            st.write(item["answer"])
    else:
        st.info("Your questions and answers will appear here after you chat with your PDFs.")

st.divider()
st.caption("Note: Scanned PDFs need OCR, which is not included. Chat history lasts for the current app session unless exported. AI answers can make mistakes, so verify important information against the PDF.")
