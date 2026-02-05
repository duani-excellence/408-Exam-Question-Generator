from google.adk.agents import LlmAgent, SequentialAgent

# Register DeepSeek LiteLLM provider
from adk_agent import deepseek_litellm  # noqa: F401

from adk_agent.settings import Settings
from adk_agent.tools.retrieve import retrieve_context
from adk_agent.tools.audit import audit_question
from adk_agent.tools.save_output import save_output
from adk_agent.critic_callback import critic_before_model_callback

settings = Settings()

spec_agent = LlmAgent(
    name="SpecAgent",
    model=settings.tool_model,
    description="Parses user request into a generation spec.",
    instruction=(
        "You are a spec parser for exam question generation. "
        "Convert the user request into a JSON object with keys: "
        "year (int or null), subject (string or null), type (single|multiple|judge|short|analysis), "
        "difficulty (easy|medium|hard|null), count (int, default 1), constraints (string or null). "
        "Return ONLY JSON with no extra text."
    ),
    output_key="spec",
)

retriever_agent = LlmAgent(
    name="RetrieverAgent",
    model=settings.tool_model,
    description="Retrieves relevant context from the local corpus.",
    instruction=(
        "Using the spec JSON in {spec}, craft a short retrieval query. "
        "Call the retrieve_context tool exactly once. "
        "After the tool call, output ONLY the returned context string."
    ),
    tools=[retrieve_context],
    output_key="retrieved",
)

writer_agent = LlmAgent(
    name="QuestionWriter",
    model=settings.tool_model,
    description="Writes 408-style questions in JSON format.",
    instruction=(
        "You are an expert 408 exam question writer. Use the spec {spec} and context {retrieved}. "
        "Generate count questions if count>1, else one question. "
        "Output strict JSON: a single object or a list of objects. Do NOT wrap in Markdown fences. "
        "Each question object must include: id, year, subject, type, stem, options, answer, explanation, tags, source. "
        "The 'type' field must be one of: single, multiple, judge, short, analysis. "
        "For single-choice, set answer to the option label (A/B/C/D), not the option text. "
        "Use Markdown in stem/explanation if needed. Do not include audit. Do not add any extra text. "
        "For single-choice, ensure exactly one correct answer and options length >= 4."
    ),
    output_key="draft",
)

critic_agent = LlmAgent(
    name="CriticAgent",
    model=settings.tool_model,
    description="Audits questions and adds an audit block.",
    instruction=(
        "You are a strict reviewer. Input question JSON is in {draft}. "
        "For each question, call audit_question to compute the audit object. "
        "Return the final JSON with an audit field added per question. "
        "Then call save_output exactly once with the final JSON. "
        "The tool will strip audit fields and write to an output file. "
        "Keep other fields unchanged. Output ONLY JSON."
    ),
    tools=[audit_question, save_output],
    before_model_callback=critic_before_model_callback,
    output_key="final",
)

root_agent = SequentialAgent(
    name="QuestionPipeline",
    description="RAG + multi-agent pipeline for 408-style questions with audit.",
    sub_agents=[spec_agent, retriever_agent, writer_agent, critic_agent],
)
