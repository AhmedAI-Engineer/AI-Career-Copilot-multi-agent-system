# AI Career Copilot — Multi-Agent System

🌐 **Live Web App:** [ahmedai-engineer.github.io/AI-Career-Copilot-multi-agent-system](https://ahmedai-engineer.github.io/AI-Career-Copilot-multi-agent-system/)

A stateful **LangGraph** multi-agent pipeline that parses a candidate's PDF resume, evaluates fit against a target job description (`0–100` score), and dynamically routes execution to either a **Cover Letter Writer** or a **Skill-Gap Advisor** powered by **Groq (Llama 3.3 70B)**—complete with an interactive web app usable by anyone in-browser (no setup required) and an optional FastAPI server.

---

## Architecture & Agent Workflow

```text
START
│
▼
resume_analyzer ──► Extracts top technical skills & strongest projects from PDF resume
│
▼
job_matcher ──► Compares resume summary vs. job description; outputs SCORE (0–100) + ANALYSIS
│
▼
route_after_match ──► Conditional LangGraph edge based on match_score
├── score >= 60 ───► cover_letter_writer ──► Drafts a tailored 150–200 word cover letter
└── score < 60 ───► skill_gap_advisor ──► Generates 3 actionable skill/project recommendations
│
▼
END
```

### Key Components
- **Shared Graph State (`AgentState`):** Carries `resume_text`, `job_description`, `resume_summary`, `match_score`, `match_analysis`, and `final_output` cleanly across nodes.
- **PDF Resume Ingestion:** Reads structured text directly from local PDF resumes using `pypdf.PdfReader`.
- **Conditional Agentic Routing:** Uses `StateGraph.add_conditional_edges` via `route_after_match` to branch between application drafting and upskilling guidance rather than following a fixed linear prompt chain.

---

## Tech Stack

- **Orchestration:** LangGraph (`StateGraph`), LangChain
- **LLM Inference:** Groq (`langchain-groq`, Llama 3.3 70B)
- **Document Parsing:** `pypdf`
- **Configuration:** `python-dotenv`

---

## Repository Structure

```text
AI-Career-Copilot-multi-agent-system/
├── docs/
│   └── index.html        # Interactive Web App (PDF.js parser, LangGraph visualizer, BYOK Groq + Instant Mode)
├── backend/
│   ├── main.py           # FastAPI server wrapping build_graph() (/health, /analyze)
│   └── requirements.txt  # FastAPI + LangGraph server dependencies
├── agent.py              # LangGraph state graph, agent nodes, conditional router & CLI entrypoint
├── requirements.txt      # Core CLI dependencies (python-dotenv, langgraph, langchain, langchain-groq, pypdf)
├── render.yaml           # Render Web Service config for FastAPI backend
├── vercel.json           # Vercel static config for docs/index.html
├── data/                 # Resume PDF directory (includes sample CV PDF)
├── .env.example          # Environment variable template for GROQ_API_KEY
└── .gitignore
```

---

### Optional FastAPI Web Server (`backend/main.py`)

```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

- `GET http://localhost:8000/health` → `{"status": "ok", ...}`
- `POST http://localhost:8000/analyze` → multipart form (`job_description`, `resume_file` or `resume_text`, optional `groq_api_key`)

---

## Setup & Usage (CLI)

1. **Clone the repository**
```bash
git clone https://github.com/AhmedAI-Engineer/AI-Career-Copilot-multi-agent-system.git
cd AI-Career-Copilot-multi-agent-system
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure your Groq API key**
Copy `.env.example` to `.env` in the project root and replace the placeholder with your API key from [Groq Console](https://console.groq.com/keys) (or export `GROQ_API_KEY` in your shell):
```bash
cp .env.example .env
# Edit .env and set:
# GROQ_API_KEY=your_api_key_here
```

4. **Run the copilot**
By default, `agent.py` uses `data/Ahmed_Awan_CV.pdf`:
```bash
python agent.py
```
To evaluate a different PDF resume, pass the `--resume` flag:
```bash
python agent.py --resume path/to/your_resume.pdf
```

5. **Provide a multi-paragraph job description**
Paste the full job description (blank lines between paragraphs are supported). When finished, type `END` on a new line and press `Enter` (or send EOF with `Ctrl+D` on macOS/Linux or `Ctrl+Z` then `Enter` on Windows) to run the multi-agent workflow.
