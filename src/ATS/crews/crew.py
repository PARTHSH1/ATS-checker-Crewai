import os
from typing import Dict, List

from crewai import LLM, Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

llm = LLM(model=os.getenv("ATS_MODEL", "groq/llama-3.3-70b-versatile"), temperature=0)


class ContentReview(BaseModel):
    score: float = Field(0, description="Content match score 0-100")
    strengths: List[str] = Field(default_factory=list)
    gaps: List[str] = Field(default_factory=list)


class FormatReview(BaseModel):
    score: float = Field(0, description="ATS readability score 0-100")
    issues: List[str] = Field(default_factory=list)


class SectionReview(BaseModel):
    scores: Dict[str, float] = Field(
        default_factory=dict, description="Score 0-100 per section, e.g. {'experience': 70}"
    )
    comments: Dict[str, str] = Field(default_factory=dict, description="One short comment per section")
    recommendations: List[str] = Field(default_factory=list, description="Concrete edits to raise the match")


@CrewBase
class ResumeCrew:
    """Three independent reviewers. The overall score is computed in Python, not by an LLM."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def content_matching_agent(self) -> Agent:
        return Agent(config=self.agents_config["content_matching_agent"], llm=llm, verbose=True)

    @agent
    def format_matching_agent(self) -> Agent:
        return Agent(config=self.agents_config["format_matching_agent"], llm=llm, verbose=True)

    @agent
    def section_specific_agent(self) -> Agent:
        return Agent(config=self.agents_config["section_specific_agent"], llm=llm, verbose=True)

    @task
    def content_match_task(self) -> Task:
        return Task(
            config=self.tasks_config["content_match_task"],
            agent=self.content_matching_agent(),
            output_pydantic=ContentReview,
        )

    @task
    def format_match_task(self) -> Task:
        return Task(
            config=self.tasks_config["format_match_task"],
            agent=self.format_matching_agent(),
            output_pydantic=FormatReview,
        )

    @task
    def section_specific_task(self) -> Task:
        return Task(
            config=self.tasks_config["section_specific_task"],
            agent=self.section_specific_agent(),
            output_pydantic=SectionReview,
        )

    @crew
    def crew(self) -> Crew:
        return Crew(agents=self.agents, tasks=self.tasks, process=Process.sequential, verbose=True)
