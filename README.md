# ResumeMatch AI

**Local-first resume coaching with semantic ML embeddings, FAISS retrieval, and a RAG-powered LLM.** This is a portfolio-ready application, **not a validated automated hiring or applicant ranking system**.

## Features

- PDF/TXT resume upload or pasted resume; pasted job description
- Local Sentence Transformers `all-MiniLM-L6-v2` embeddings
- Cosine similarity over mean-pooled chunk embeddings (**not a job-fit percentage**)
- FAISS retrieval of resume evidence against job-description chunks (avoids self-matching)
- Transparent exact keyword skill overlap/gaps; not an exhaustive skill ontology
- Optional local Ollama `qwen2.5:3b` grounded coaching with traceable chunk labels
- FastAPI backend with OpenAPI docs and Streamlit dashboard
- File size/page limits, bounded requests, health endpoint, CI, tests, Docker Compose
- No database; document text is not intentionally stored by application code

## Architecture

```text
Browser -> Streamlit UI -> FastAPI /api/v1/analyze
                                |-> chunk + embed resume/job (MiniLM)
                                |-> normalized cosine similarity
                                |-> FAISS job-chunk -> resume-chunk retrieval
                                |-> skill keyword analysis
                                `-> optional Ollama/Qwen -> cited coaching report
```

## Local setup (recommended)

Python **3.11** recommended. Ollama requires a separate install and model download. All dependencies/models are free to use locally, but first-time downloads require internet, and local hardware/electricity have costs.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

Start Ollama (desktop app or `ollama serve`), then in **two terminals**:

```bash
uvicorn backend.api:app --host 127.0.0.1 --port 8000
streamlit run app.py
```

Open `http://localhost:8501`. API docs: `http://127.0.0.1:8000/docs`. Use `sample_resume.txt` and `sample_job.txt` to demo. Disable the LLM checkbox if Ollama is not installed. The first analysis downloads the embedding model.

### Docker Compose (optional)

```bash
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:3b
```

Open `http://localhost:8501`. The embedding model downloads on first use in the API container. Docker Ollama may be slow on CPU; native local setup is simpler on many laptops. This compose configuration is for **local development**, not Internet exposure.

## API example

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"resume":"Python and Docker projects", "job":"Python and Java backend experience", "generate_report":false}'
```

Returns `similarity`, `matched_skills`, `missing_skills`, `evidence`, `note`, `report`, and `report_status`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
