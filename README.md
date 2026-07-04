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

## 🖥️ Frontend + Backend

**Frontend** ([`frontend/index.html`](frontend/index.html)) — open directly in a browser, no build step required.

**Backend** ([`app.py`](app.py)) — a Flask API exposing `POST /analyze`, which runs the notebook's real matching logic: sentence-transformer embeddings (`all-MiniLM-L6-v2`) + cosine similarity for the match score, and word/phrase-boundary skill extraction for the resume/job/missing skill lists.

### Run it

```bash
pip install -r requirements.txt
python app.py
```

This starts the API at `http://localhost:5000`. Then just open `frontend/index.html` in a browser — it automatically calls the backend for scoring. If the backend isn't running, it falls back to a lightweight in-browser approximation so the UI still works standalone.

**Features**
- Upload a resume and job description as **PDF, DOCX, or TXT** (parsed client-side), or paste text directly
- Real match score from sentence-transformer embeddings when the backend is running, with an automatic local fallback
- Scan animation, then a match score, resume skills detected, job-required skills, and missing skills
- Black-and-white, terminal-inspired UI

**Upload and scan**

![Upload and scan](docs/screenshots/upload-and-scan.png)

**Results**

![Scan results](docs/screenshots/scan-results.png)

### Deploying

To use this beyond your own machine, deploy `app.py` (e.g. Render, Railway, Fly.io) and update `API_BASE` near the top of the `<script>` in `frontend/index.html` to point at the deployed URL.

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
nltk
```
