"""
ATS Resume Analyzer — backend API

Exposes POST /analyze, which takes resume text + job description text and
returns a match score (via sentence-transformer embeddings + cosine similarity,
same approach as notebooks/analysis.ipynb) plus detected skills on each side
and the skills missing from the resume.

Run:
    pip install -r requirements.txt
    python app.py

Then point the frontend (frontend/index.html) at this server — see README.md
for the fetch() wiring.
"""

import re
from functools import lru_cache

from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)  # allow the static frontend (opened from file:// or another origin) to call this API

# ---------------------------------------------------------------------------
# Text cleaning (mirrors notebooks/analysis.ipynb's clean_resume, with a
# graceful fallback if NLTK data isn't downloaded on this machine yet)
# ---------------------------------------------------------------------------

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg in ("stopwords", "wordnet"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words("english"))
    _NLTK_READY = True
except Exception:
    _NLTK_READY = False
    _lemmatizer = None
    _stop_words = {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
        "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
        "both", "but", "by", "could", "did", "do", "does", "doing", "down", "during", "each",
        "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
        "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
        "out", "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
        "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
        "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
        "you", "your", "yours", "yourself", "yourselves",
    }


def clean_resume(text: str) -> str:
    text = re.sub(r"\S+@\S+", " ", text)          # remove emails
    text = re.sub(r"\d+", " ", text)               # remove numbers & phone no
    text = re.sub(r"http\S+", " ", text)           # remove URLs
    text = re.sub(r"[^a-zA-Z]", " ", text)         # remove special characters
    text = text.lower()
    words = text.split()
    if _NLTK_READY:
        words = [_lemmatizer.lemmatize(w) for w in words if w not in _stop_words]
    else:
        words = [w for w in words if w not in _stop_words]
    return " ".join(words)


# ---------------------------------------------------------------------------
# Skill extraction — matches on whole words/phrases only (not raw substrings),
# so short skills like "c" or "ml" can't false-positive inside unrelated words.
# ---------------------------------------------------------------------------

SKILL_KEYWORDS = [
    "python", "java", "c++", "c", "javascript", "html", "css",
    "sql", "mysql", "postgresql", "mongodb",
    "pandas", "numpy", "matplotlib", "seaborn",
    "machine learning", "deep learning", "ml", "dl",
    "tensorflow", "pytorch", "scikit-learn", "sklearn",
    "excel", "power bi", "powerbi", "tableau",
    "nlp", "computer vision",
    "flask", "django", "rest api", "api",
    "aws", "azure", "gcp", "docker", "kubernetes",
]


def extract_skills(cleaned_text: str) -> list:
    tokens = re.split(r"[^a-z0-9+\-]+", cleaned_text)
    tokens = [t for t in tokens if t]
    token_set = set(tokens)
    normalized = " " + " ".join(tokens) + " "

    found = set()
    for skill in SKILL_KEYWORDS:
        if " " in skill:
            if f" {skill} " in normalized:
                found.add(skill)
        else:
            if skill in token_set:
                found.add(skill)
    return sorted(found)


# ---------------------------------------------------------------------------
# Embedding model — loaded once, lazily, on first request
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def compute_match_score(resume_clean: str, job_clean: str) -> float:
    model = get_model()
    embeddings = model.encode([resume_clean, job_clean])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(sim) * 100, 2)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": get_model.cache_info().currsize > 0})


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    resume_text = (data.get("resume_text") or "").strip()
    job_text = (data.get("job_text") or "").strip()

    if not resume_text or not job_text:
        return jsonify({"error": "Both resume_text and job_text are required."}), 400

    resume_clean = clean_resume(resume_text)
    job_clean = clean_resume(job_text)

    try:
        match_score = compute_match_score(resume_clean, job_clean)
    except Exception as e:
        return jsonify({"error": f"Failed to compute match score: {e}"}), 500

    resume_skills = extract_skills(resume_clean)
    job_skills = extract_skills(job_clean)
    missing_skills = sorted(set(job_skills) - set(resume_skills))

    return jsonify({
        "match_score": match_score,
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "missing_skills": missing_skills,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
