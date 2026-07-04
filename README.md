## 📊 Resume–Job Match Analysis (ATS Logic)

This project analyzes how well a resume matches a job description using
skill extraction and matching logic.

### 🔹 Sample Output

Resume 8 vs Job 100
Match Score: 30.12%

**Resume Skills Detected:**
- Python, SQL, Machine Learning, Deep Learning, NLP, NumPy, MySQL, API, HTML, C

**Job Required Skills Detected:**
- C

**Missing Skills:**
- None

### 🔹 How It Works
- Extracts skills from resumes and job descriptions using a predefined skill set
- Compares overlap between resume skills and job-required skills
- Calculates a match score based on skill coverage
- Highlights missing skills to guide resume improvement

### 🔹 Use Case
This system simulates an Applicant Tracking System (ATS) used by recruiters
to automatically screen resumes against job descriptions.

---

## 🖥️ Frontend

A standalone, in-browser frontend lives in [`frontend/index.html`](frontend/index.html). Open it directly in a browser — no build step or server required.

**Features**
- Upload a resume and job description as **PDF, DOCX, or TXT** (parsed entirely client-side), or paste text directly
- Runs a scan animation, then shows a match score, resume skills detected, job-required skills, and missing skills
- Matching runs fully in-browser via word/phrase-boundary skill extraction + cosine similarity over word frequencies — a lightweight JS approximation of the sentence-transformer logic in the notebook
- Black-and-white, terminal-inspired UI

**Upload and scan**

![Upload and scan](docs/screenshots/upload-and-scan.png)

**Results**

![Scan results](docs/screenshots/scan-results.png)

### Connecting to the real ML model

The frontend currently approximates the notebook's matching logic in JavaScript so it works standalone. To use the actual sentence-transformer model instead:

1. Build out `app.py` as a Flask API exposing an `/analyze` endpoint that runs the notebook's `analyze_match` logic (sentence-transformer embeddings + cosine similarity)
2. Update the frontend's scan handler to `fetch("/analyze", {...})` with the resume/job text instead of computing the score locally
3. Everything else (UI, upload parsing, results display) stays the same

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
nltk
```
