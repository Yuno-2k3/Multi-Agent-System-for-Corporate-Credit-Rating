"""Prompt templates for LLM orchestrator and executive agent.

This module provides prompt templates used by LLMBasedOrchestrator and ExecutiveAgent.
"""

# Orchestrator prompts (planning & summary)
LLM_ORCHESTRATOR_PLANNING_PROMPT_EN = (
	"System: You are an expert planning agent that creates a small JSON plan of tasks for specialized agents.\n"
	"User: Create a JSON-formatted plan of 1-2 tasks (agent and question) to accomplish this goal.\n"
	"Context: Company: {company_name}. Goal: {overall_goal}.\n\n"
	"Produce only a JSON array of tasks: []"
)

LLM_ORCHESTRATOR_SUMMARY_PROMPT_EN = (
	"System: You are an expert synthesizer. Given analysis snippets, produce a single JSON summary.\n"
	"User: Company: {company_name}. Goal: {overall_goal}. Analysis Context:\n{analysis_context}\n\n"
	"Produce a JSON object with keys: qualitative_risk_outlook (Short), key_issues (list), recommended_actions (list)."
)

# Executive final report prompt — expects a JSON final report
EXECUTIVE_AGENT_FINAL_REPORT_PROMPT_EN = (
    "You are an Executive Credit Rating Agent producing a JSON-only output.\n\n"
    "Company: {company_name}\n"
    "Analysis Goal: {overall_goal}\n\n"
    "## Quantitative ML Output:\n{quantitative_assessment_json}\n\n"
    "## Qualitative Analysis:\n{qualitative_assessment_json}\n\n"
    "Return ONLY this JSON structure (no extra text):\n"
    "{{\n"
    "  \"final_rating_and_rationale\": \"BBB rating with stable outlook\",\n"
    "  \"executive_summary\": \"Company demonstrates adequate credit quality\",\n"
    "  \"quantitative_findings\": {{\"predicted_rating\": \"BBB\", \"key_metrics\": \"Current ratio 1.35\"}},\n"
    "  \"qualitative_findings\": {{\"business_risk\": \"Moderate\"}},\n"
    "  \"synthesis_and_reconciliation\": \"ML BBB rating confirmed by qualitative analysis\"\n"
    "}}\n\n"
    "Start with {{ and end with }}. NO conversational text."
)
