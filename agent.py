"""
STEP 2: LangGraph Multi-Agent Career Copilot (100% free - uses Groq)

This is your first real AGENT - it doesn't just answer one question,
it makes a DECISION about what to do next based on the result of a step.

Flow:
    resume_analyzer -> job_matcher -> (decision) -> cover_letter_writer
                                                  -> skill_gap_advisor

If your resume is a strong match for the job -> it writes a cover letter.
If it's a weak match -> it tells you what skills/projects to add instead.

Before running:
1. pip install -r requirements.txt
2. Get a free key at https://console.groq.com/keys
3. Copy .env.example to .env and set GROQ_API_KEY (or export GROQ_API_KEY="your-key-here")
4. Run: python agent.py (optionally pass --resume path/to/resume.pdf)
"""

import argparse
import os
import re
from typing import TypedDict
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESUME_PATH = os.path.join(BASE_DIR, "data", "Ahmed_Awan_CV.pdf")

# Load .env from the SAME folder as this script, no matter where you run it from
env_path = os.path.join(BASE_DIR, ".env")
load_dotenv(dotenv_path=env_path)


def get_llm() -> ChatGroq:
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            f"GROQ_API_KEY is not set. Checked environment and .env at: {env_path}\n"
            "Get a free key at https://console.groq.com/keys, copy .env.example to .env, "
            "and set GROQ_API_KEY=your_api_key_here."
        )
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)


def invoke_llm(prompt: str) -> str:
    llm = get_llm()
    try:
        response = llm.invoke(prompt)
    except Exception as exc:
        raise RuntimeError(f"LLM invocation failed: {exc}") from exc
    return response.content


# 1. STATE: the shared "clipboard" every agent reads from and writes to
class AgentState(TypedDict):
    resume_text: str
    job_description: str
    resume_summary: str
    match_score: int
    match_analysis: str
    final_output: str


# 2. HELPER: extract raw text from the resume PDF
def load_resume_text(pdf_path: str) -> str:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Resume PDF not found at: {pdf_path}")
    try:
        reader = PdfReader(pdf_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF '{pdf_path}': {exc}") from exc
    if not text:
        raise ValueError(f"No extractable text found in resume PDF: {pdf_path}")
    return text


# 3. NODE 1: Resume Analyzer agent
def resume_analyzer(state: AgentState) -> dict:
    print("[Resume Analyzer] reading and summarizing your resume...")
    prompt = f"""Read this resume and list, in plain bullet points:
- Top 5 technical skills
- Top 3 strongest projects with one-line impact each

Resume:
{state['resume_text']}
"""
    content = invoke_llm(prompt)
    return {"resume_summary": content}


# 4. NODE 2: Job Matcher agent
def job_matcher(state: AgentState) -> dict:
    print("[Job Matcher] comparing resume against the job description...")
    prompt = f"""Compare this resume summary against the job description.

Resume summary:
{state['resume_summary']}

Job description:
{state['job_description']}

Respond in exactly this format:
SCORE: <a number from 0 to 100 representing how strong the match is>
ANALYSIS: <2-3 sentences on matching strengths and 2-3 sentences on gaps>
"""
    result = invoke_llm(prompt)

    # Parse the SCORE line safely using regex and clamp to 0..100
    score = 50
    for line in result.splitlines():
        if line.strip().upper().startswith("SCORE"):
            match = re.search(r"\b(100|[1-9]?\d)\b", line)
            if match:
                score = max(0, min(100, int(match.group(1))))
            break

    return {"match_score": score, "match_analysis": result}


# 5. DECISION FUNCTION: this is the "agentic" part - deciding what happens next
def route_after_match(state: AgentState) -> str:
    if state["match_score"] >= 60:
        print(f"[Decision] Score {state['match_score']} -> strong match, writing cover letter")
        return "cover_letter_writer"
    else:
        print(f"[Decision] Score {state['match_score']} -> weak match, suggesting skill gaps instead")
        return "skill_gap_advisor"


# 6a. NODE 3a: Cover Letter Writer agent (only runs if match is strong)
def cover_letter_writer(state: AgentState) -> dict:
    print("[Cover Letter Writer] drafting a tailored cover letter...")
    prompt = f"""Write a short, confident cover letter (150-200 words) for this job,
based on the resume summary. Highlight the strongest matching points.

Resume summary:
{state['resume_summary']}

Job description:
{state['job_description']}
"""
    content = invoke_llm(prompt)
    return {"final_output": content}


# 6b. NODE 3b: Skill Gap Advisor agent (only runs if match is weak)
def skill_gap_advisor(state: AgentState) -> dict:
    print("[Skill Gap Advisor] identifying what to learn/build next...")
    prompt = f"""Based on this gap analysis, give 3 specific, actionable
recommendations: what skills to learn or what project to build to become
a strong match for this job.

Gap analysis:
{state['match_analysis']}
"""
    content = invoke_llm(prompt)
    return {"final_output": content}


# 7. BUILD THE GRAPH
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("resume_analyzer", resume_analyzer)
    graph.add_node("job_matcher", job_matcher)
    graph.add_node("cover_letter_writer", cover_letter_writer)
    graph.add_node("skill_gap_advisor", skill_gap_advisor)

    graph.add_edge(START, "resume_analyzer")
    graph.add_edge("resume_analyzer", "job_matcher")

    # this is the conditional edge - the graph BRANCHES based on the result
    graph.add_conditional_edges(
        "job_matcher",
        route_after_match,
        {
            "cover_letter_writer": "cover_letter_writer",
            "skill_gap_advisor": "skill_gap_advisor",
        },
    )

    graph.add_edge("cover_letter_writer", END)
    graph.add_edge("skill_gap_advisor", END)

    return graph.compile()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Career Copilot - LangGraph Multi-Agent Resume Matcher"
    )
    parser.add_argument(
        "--resume",
        default=DEFAULT_RESUME_PATH,
        help=f"Path to resume PDF (default: {DEFAULT_RESUME_PATH})",
    )
    return parser.parse_args()


def read_job_description() -> str:
    print("Paste the job description (multi-paragraph supported).")
    print("Type 'END' on its own line (or press Ctrl+D / Ctrl+Z then Enter) when done:")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main():
    args = parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        print(f"GROQ_API_KEY is not set. Checked environment and .env at: {env_path}")
        print("Setup instructions:")
        print("  1. Get a free API key at https://console.groq.com/keys")
        print("  2. Copy .env.example to .env and add: GROQ_API_KEY=your_api_key_here")
        print('     (or run: export GROQ_API_KEY="your-key-here")')
        return

    if not os.path.exists(args.resume):
        print(f"Error: Resume PDF not found at: {args.resume}")
        print("Pass a valid path with --resume path/to/resume.pdf")
        return

    try:
        resume_text = load_resume_text(args.resume)
    except Exception as exc:
        print(f"Error loading resume: {exc}")
        return

    job_description = read_job_description()
    if not job_description:
        print("Error: Job description cannot be empty.")
        return

    app = build_graph()

    try:
        result = app.invoke({
            "resume_text": resume_text,
            "job_description": job_description,
        })
    except Exception as exc:
        print(f"Error running agent pipeline: {exc}")
        return

    print("\n===== FINAL OUTPUT =====\n")
    print(result["final_output"])


if __name__ == "__main__":
    main()
