# AI PDF Study Assistant

A beginner-friendly Streamlit project that lets students upload text-based PDFs, ask questions grounded in the documents, generate summaries and study questions, and practise with MCQs.

## Features
- Upload multiple PDF files
- Extract text page by page with PyMuPDF
- Split text into overlapping chunks
- Embed chunks with Sentence Transformers (`all-MiniLM-L6-v2`)
- Retrieve relevant chunks using cosine similarity
- Generate answers with Gemini, with source PDF/page references
- Generate summaries, study questions, and MCQ quizzes
- Score quizzes and show explanations
- Keep chat history during the current Streamlit session and export it as JSON

## Requirements
- Windows/macOS/Linux
- Python 3.10 or newer
- Gemini API key
- Internet connection for installing packages, downloading the embedding model the first time, and Gemini requests

## Windows setup (VS Code)
1. Extract this ZIP.
2. In VS Code, choose **File → Open Folder** and open the folder containing `app.py` and `requirements.txt`.
3. Open **Terminal → New Terminal**. If PowerShell blocks activation, open a Command Prompt terminal instead.
4. Run:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Create a file named `.env` in the same folder as `app.py`:
   ```text
   GEMINI_API_KEY=PASTE_YOUR_KEY_HERE
   ```
   Get a key from https://aistudio.google.com/app/apikey. Never share the key or commit `.env` to GitHub.
6. Start the app:
   ```cmd
   streamlit run app.py
   ```
7. Streamlit will show a local URL, usually http://localhost:8501. Open it in your browser.

## How it works
This project uses retrieval-augmented generation (RAG):
1. Extract PDF text and split it into chunks.
2. Convert chunks into embeddings (numeric vectors).
3. Convert the user's question into an embedding.
4. Compare vectors using cosine similarity and retrieve the most relevant chunks.
5. Send the retrieved text to Gemini with instructions to answer only from the PDF context.
6. Show the answer and retrieved PDF/page references.

## Limitations
- Scanned/image-only PDFs are not supported because OCR is not included.
- The embedding model downloads on first use and may take several minutes.
- Gemini features require an API key and internet connection; API usage may be subject to account limits or charges.
- Chat history is held in Streamlit session state, not a permanent database. Export it if you need to keep it.
- AI-generated answers, summaries, and questions may contain mistakes. Verify important details against the source PDF.
- This is an educational portfolio project, not a production-grade document platform.

## Suggested resume description
**AI PDF Study Assistant | Python, Streamlit, RAG, Sentence Transformers, Gemini API**
Built a PDF-based study assistant that extracts and chunks document text, retrieves relevant passages using semantic embeddings and cosine similarity, and uses a Gemini model to generate context-grounded answers with page references, summaries, study questions, and scored MCQ quizzes.

Only include features you have personally run and tested.
