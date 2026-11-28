"""ATS checker: score a resume against a job description.

Usage:
    python main.py --resume path/to/resume.pdf --job https://company.com/job/123
    python main.py --resume resume.docx --job job_description.txt
"""
import argparse
import json
import os
import re
from typing import List

import docx
import pdfplumber
import requests
from bs4 import BeautifulSoup
from crewai import LLM
from crewai.flow.flow import Flow, listen, start
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from crews.crew import ResumeCrew, ContentReview, FormatReview, SectionReview
from scoring import (
    clamp_score,
    computed_content_score,
    extract_json,
    final_score,
    keyword_coverage,
    parse_keyword_list,
    semantic_similarity,
    tfidf_cosine,
)

load_dotenv()

MODEL = os.getenv("ATS_MODEL", "groq/llama-3.3-70b-versatile")
MAX_JOB_CHARS = 15000
MAX_RESUME_CHARS = 15000
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/126.0 Safari/537.36"
}
SUPPORTED_RESUME = (".pdf", ".docx", ".html", ".htm", ".txt")


def _clean(text: str) -> str:
    text = re.sub(r"[ \t ]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def extract_resume_text(path: str) -> str:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Resume not found: {path}")
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif ext == ".docx":
        doc = docx.Document(path)
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:  # many resume templates put content in tables
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(parts)
    elif ext in (".html", ".htm"):
        with open(path, "r", encoding="utf-8") as f:
            text = BeautifulSoup(f.read(), "html.parser").get_text("\n")
    elif ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        raise ValueError(f"Unsupported resume format '{ext}'. Use one of: {', '.join(SUPPORTED_RESUME)}")

    text = _clean(text)
    if not text:
        raise ValueError("No text could be extracted from the resume (is it a scanned image PDF?).")
    return text[:MAX_RESUME_CHARS]


def load_job_description(source: str) -> str:
    """Load a JD from a local .txt/.html file or a URL."""
    if os.path.isfile(source):
        with open(source, "r", encoding="utf-8") as f:
            raw = f.read()
        if source.lower().endswith((".html", ".htm")):
            raw = BeautifulSoup(raw, "html.parser").get_text("\n")
        text = _clean(raw)
    else:
        resp = requests.get(source, headers=REQUEST_HEADERS, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form"]):
            tag.decompose()
        body = soup.find("main") or soup.find("article") or soup.body or soup
        text = _clean(body.get_text("\n"))

    if len(text) < 200:
        raise ValueError(
            "Job description is too short. The page is probably rendered with JavaScript or needs a login "
            "(e.g. LinkedIn). Copy the JD into a .txt file and pass that path with --job instead."
        )
    return text[:MAX_JOB_CHARS]


KEYWORD_PROMPT = """Extract the hard-skill keywords from the {kind} below.

Rules:
- Only technologies, programming languages, frameworks, libraries, tools, cloud services,
  databases, methodologies and certifications.
- No soft skills, no company descriptions, no personal information.
- Use the canonical name (e.g. "PostgreSQL", "Kubernetes", "scikit-learn").
- Reply with JSON only, exactly in this shape: {{"keywords": ["Python", "FastAPI", "Docker"]}}

{kind_upper}:
\"\"\"
{text}
\"\"\"
"""


class ATSState(BaseModel):
    resume_path: str = ""
    job_source: str = ""
    resume_text: str = ""
    job_text: str = ""
    resume_keywords: List[str] = Field(default_factory=list)
    job_keywords: List[str] = Field(default_factory=list)
    metrics: dict = Field(default_factory=dict)
    report: dict = Field(default_factory=dict)


def _task_output(output, model_cls):
    """Get a pydantic object from a CrewAI TaskOutput, falling back to parsing raw JSON."""
    if getattr(output, "pydantic", None) is not None:
        return output.pydantic
    data = extract_json(output.raw or "")
    try:
        return model_cls.model_validate(data or {})
    except Exception:
        return model_cls()


class ATSFlow(Flow[ATSState]):
    """Load -> extract keywords -> compute similarity -> LLM review -> final report."""

    @start()
    def load_inputs(self):
        if not self.state.resume_path:
            self.state.resume_path = input("Resume file path: ").strip()
        if not self.state.job_source:
            self.state.job_source = input("Job description URL or .txt path: ").strip()

        print("\n==== Extracting resume text ====")
        self.state.resume_text = extract_resume_text(self.state.resume_path)
        print("==== Loading job description ====")
        self.state.job_text = load_job_description(self.state.job_source)

    @listen(load_inputs)
    def extract_keywords(self):
        print("==== Extracting keywords ====")
        llm = LLM(model=MODEL, temperature=0)
        for kind, text, field in (
            ("resume", self.state.resume_text, "resume_keywords"),
            ("job description", self.state.job_text, "job_keywords"),
        ):
            reply = llm.call(messages=[
                {"role": "system", "content": "You extract technical keywords and reply with JSON only."},
                {"role": "user", "content": KEYWORD_PROMPT.format(kind=kind, kind_upper=kind.upper(), text=text)},
            ])
            setattr(self.state, field, parse_keyword_list(reply))

        if not self.state.job_keywords:
            raise ValueError("No keywords could be extracted from the job description.")

    @listen(extract_keywords)
    def compute_similarity(self):
        print("==== Computing similarity scores ====")
        kw_score, matched, missing = keyword_coverage(self.state.resume_keywords, self.state.job_keywords)
        tfidf = tfidf_cosine(self.state.resume_text, self.state.job_text)
        semantic = semantic_similarity(self.state.resume_text, self.state.job_text)
        self.state.metrics = {
            "keyword_coverage": round(kw_score, 3),
            "tfidf_cosine": round(tfidf, 3),
            "semantic_similarity": round(semantic, 3),
            "computed_content_score": round(computed_content_score(kw_score, semantic, tfidf), 1),
            "matched_keywords": matched,
            "missing_keywords": missing,
        }

    @listen(compute_similarity)
    def llm_review(self):
        print("==== Running LLM review crew ====")
        result = ResumeCrew().crew().kickoff(inputs={
            "resume_text": self.state.resume_text,
            "job_text": self.state.job_text[:6000],
            "resume_keywords": ", ".join(self.state.resume_keywords),
            "job_keywords": ", ".join(self.state.job_keywords),
            "missing_keywords": ", ".join(self.state.metrics["missing_keywords"]) or "none",
        })
        outputs = result.tasks_output
        return (
            _task_output(outputs[0], ContentReview),
            _task_output(outputs[1], FormatReview),
            _task_output(outputs[2], SectionReview),
        )

    @listen(llm_review)
    def build_report(self, reviews):
        content, fmt, sections = reviews
        llm_content = clamp_score(content.score)
        llm_format = clamp_score(fmt.score)
        section_scores = {k: clamp_score(v) for k, v in sections.scores.items()}
        llm_sections = sum(section_scores.values()) / len(section_scores) if section_scores else 0.0

        m = self.state.metrics
        overall = final_score(m["computed_content_score"], llm_content, llm_format, llm_sections)

        self.state.report = {
            "overall_score": overall,
            "computed": m,
            "llm_scores": {
                "content": llm_content,
                "format": llm_format,
                "sections": section_scores,
            },
            "strengths": content.strengths,
            "gaps": content.gaps,
            "format_issues": fmt.issues,
            "section_comments": sections.comments,
            "recommendations": sections.recommendations,
        }
        self._print_report()
        return self.state.report

    def _print_report(self):
        r = self.state.report
        m = r["computed"]
        print("\n" + "=" * 60)
        print(f" OVERALL ATS MATCH: {r['overall_score']} / 100")
        print("=" * 60)
        print(f" Keyword coverage     : {m['keyword_coverage'] * 100:.0f}%")
        print(f" Semantic similarity  : {m['semantic_similarity']:.2f}")
        print(f" TF-IDF cosine        : {m['tfidf_cosine']:.2f}")
        print(f" LLM content / format : {r['llm_scores']['content']:.0f} / {r['llm_scores']['format']:.0f}")
        print(f" Section scores       : {r['llm_scores']['sections']}")
        print(f"\n Matched keywords : {', '.join(m['matched_keywords']) or '-'}")
        print(f" Missing keywords : {', '.join(m['missing_keywords']) or '-'}")
        for title, items in (("Strengths", r["strengths"]), ("Gaps", r["gaps"]),
                             ("Format issues", r["format_issues"]),
                             ("Recommendations", r["recommendations"])):
            if items:
                print(f"\n {title}:")
                for item in items:
                    print(f"  - {item}")


def analyze(resume_path: str, job_source: str) -> dict:
    """Run the full pipeline and return the report dict (used by evaluate.py)."""
    return ATSFlow().kickoff(inputs={"resume_path": resume_path, "job_source": job_source})


def main():
    parser = argparse.ArgumentParser(description="Score a resume against a job description.")
    parser.add_argument("--resume", "-r", default="", help="Resume path (.pdf, .docx, .html, .txt)")
    parser.add_argument("--job", "-j", default="", help="Job description URL or local .txt/.html file")
    parser.add_argument("--out", "-o", default="ats_report.json", help="Where to save the JSON report")
    args = parser.parse_args()

    report = ATSFlow().kickoff(inputs={"resume_path": args.resume, "job_source": args.job})
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {args.out}")


if __name__ == "__main__":
    main()
