# llm-data-governance-framework

AI-Driven Governance Framework for Automated Data Quality Validation in LLM Training Pipelines. Detects PII, toxicity, and duplicates in text data via a FastAPI backend and React UI.

---

## Setup

> [!IMPORTANT]
> **`HF_TOKEN` location depends on how you obtained the project:**
> - **From the `code.zip` archive** (e.g. attached to the thesis submission): a pre-configured `.env` file is already included at the project root after extraction — no further token setup is needed. Just unzip and proceed.
> - **From GitHub:** the repository does not (and must not) ship a `.env` file. The `HF_TOKEN` value is provided in the `code.zip` archive bundled with the thesis; copy it into a new `.env` file at the project root as described in step 3 below.

### Prerequisites

- Python 3.10–3.13 (required — 3.9 and 3.14+ lack wheels for PyTorch and spaCy; **3.11 recommended**)
- Node.js 18+ and npm (for the UI)

---

### 1. Clone the repository

```bash
git clone https://github.com/momio/llm-data-governance-framework.git
cd llm-data-governance-framework
```

---

### 2. Ensure you have Python 3.12 or 3.13

Check your version first:

```bash
python3 --version
```

If you're outside the 3.10–3.13 range, install 3.11 via `pyenv` (recommended):

**Mac / Linux**
```bash
brew install pyenv        # if pyenv is not installed
pyenv install 3.11
```

**Windows**

Download and install Python 3.12 from [python.org](https://www.python.org/downloads/).

---

### 3. Configure Hugging Face access (required for ab-ai PII model)

> [!IMPORTANT]
> The cascade ensemble's Stage 3 detector uses [`ab-ai/pii_model`](https://huggingface.co/ab-ai/pii_model), which is a **gated model**. You **must** complete this step before installing dependencies — without an authenticated `HF_TOKEN` the cascade silently falls back to regex + spaCy only, and **the evaluation results reported in the thesis will not be reproducible**.

1. **Request access** to the model — visit https://huggingface.co/ab-ai/pii_model while signed in and click "Agree and access repository". Approval is usually instant.
2. **Create a token** with `read` scope at https://huggingface.co/settings/tokens.
3. **Add it to a `.env` file** at the project root:
   ```bash
   echo "HF_TOKEN=hf_your_token_here" > .env
   ```

The token referenced in the thesis document can be pasted directly into this file. `.env` is gitignored, and the token is loaded automatically via `python-dotenv` when the detector initializes.

---

### 4. Create a Python virtual environment

**Mac / Linux — system Python 3.12/3.13**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Mac / Linux — pyenv-managed Python 3.11**
```bash
pyenv exec python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt)**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` first.

---

### 5. Install Python dependencies

```bash
pip install --upgrade pip
pip install -e .
```

This installs the package in editable mode along with all runtime dependencies (FastAPI, PyTorch, Transformers, spaCy, Detoxify, etc.).

To also install dev tools (black, ruff, mypy, pytest):

```bash
pip install -e ".[dev]"
```

---

### 6. Download the spaCy model

The PII detector requires the `en_core_web_trf` transformer model:

```bash
python -m spacy download en_core_web_trf
```

> Steps 5 and 6 can be combined by running `bash scripts/preinstall.sh` on Mac/Linux.

---

### 7. Start the API server

```bash
uvicorn src.api.main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs are at `http://localhost:8000/docs`.

---

### 8. Set up and start the UI (optional)

```bash
cd ui
npm install
npm run dev
```

The UI will be available at `http://localhost:3000` (Vite default).

---

## Project structure

```
src/
  api/          FastAPI application and request/response schemas
  pipeline/     Validation pipeline orchestration
  validation/
    pii/        PII detection (regex, NER, ensemble)
    toxicity/   Toxicity detection (Detoxify, HateBERT, lexical, cascade)
    deduplication/  Exact, fuzzy, and semantic duplicate detection
  utils/        Shared utilities
ui/             React + TypeScript frontend (Vite)
scripts/        Evaluation and data-generation scripts
testing_data/   Curated and public benchmark datasets
docs/           Research write-ups and result JSONs
```
