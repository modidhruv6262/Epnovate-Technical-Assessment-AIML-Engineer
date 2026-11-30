import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("internal-data-hub")

BENCHMARK_DB = {
    "generative ai": {
        "enterprise_adoption_rate": 74.5,
        "market_sentiment_score": 0.68,
        "cost_index": 128.4,
        "growth_rate_yoy": 58.2,
        "key_competitors": ["OpenAI", "Anthropic", "Google DeepMind", "Azure AI"],
    },
    "agentic workflows": {
        "enterprise_adoption_rate": 62.0,
        "market_sentiment_score": 0.76,
        "cost_index": 115.8,
        "growth_rate_yoy": 84.6,
        "key_competitors": ["LangGraph", "CrewAI", "AutoGen"],
    },
    "cybersecurity": {
        "enterprise_adoption_rate": 88.0,
        "market_sentiment_score": 0.42,
        "cost_index": 142.0,
        "growth_rate_yoy": 27.5,
        "key_competitors": ["CrowdStrike", "Palo Alto Networks", "Cloudflare"],
    },
    "cloud migration": {
        "enterprise_adoption_rate": 81.2,
        "market_sentiment_score": 0.55,
        "cost_index": 108.5,
        "growth_rate_yoy": 21.4,
        "key_competitors": ["AWS", "Microsoft Azure", "Google Cloud"],
    },
}

DEFAULT_BENCHMARK = {
    "enterprise_adoption_rate": 65.0,
    "market_sentiment_score": 0.50,
    "cost_index": 110.0,
    "growth_rate_yoy": 30.0,
    "key_competitors": ["Market Leader A", "Enterprise Suite B", "Platform C"],
}

AI_COMPLIANCE_RISKS = [
    {
        "framework": "EU AI Act",
        "severity": "High",
        "description": "Requires risk classification, technical documentation, and human oversight.",
        "mitigation": "Maintain model registry and run pre-deployment conformity checks.",
    },
    {
        "framework": "GDPR / Data Privacy",
        "severity": "Critical",
        "description": "Potential PII exposure in prompts, logs, or training pipelines.",
        "mitigation": "Enable PII redaction filters and zero-data-retention API agreements.",
    },
    {
        "framework": "NIST AI RMF",
        "severity": "Medium",
        "description": "Requires ongoing monitoring for model drift, bias, and reliability.",
        "mitigation": "Integrate automated evaluation and telemetry checks in CI/CD.",
    },
]

GENERAL_COMPLIANCE_RISKS = [
    {
        "framework": "SOC 2 Type II",
        "severity": "High",
        "description": "Requires strict access control, audit logging, and data encryption.",
        "mitigation": "Enforce TLS encryption, RBAC, and centralized audit logs.",
    },
    {
        "framework": "ISO/IEC 27001",
        "severity": "Medium",
        "description": "Requires periodic security risk assessments across enterprise systems.",
        "mitigation": "Schedule quarterly security reviews and vulnerability scans.",
    },
]


def lookup_benchmark(topic: str) -> dict:
    normalized = topic.lower()
    metrics = DEFAULT_BENCHMARK
    for key, values in BENCHMARK_DB.items():
        if key in normalized:
            metrics = values
            break
    return {"topic": topic, **metrics}


def lookup_compliance(topic: str) -> dict:
    normalized = topic.lower()
    is_ai = any(word in normalized for word in ["ai", "llm", "agent", "gpt", "model"])
    if is_ai:
        return {
            "topic": topic,
            "overall_risk_level": "High",
            "compliance_score": 78.5,
            "risks": AI_COMPLIANCE_RISKS,
            "audit_verdict": "Conditional Approval: Requires PII filtering and AI governance review.",
        }
    return {
        "topic": topic,
        "overall_risk_level": "Medium",
        "compliance_score": 88.0,
        "risks": GENERAL_COMPLIANCE_RISKS,
        "audit_verdict": "Approved: Meets baseline SOC 2 and ISO 27001 controls.",
    }


@mcp.tool()
def get_market_benchmark(topic: str) -> str:
    return json.dumps(lookup_benchmark(topic))


@mcp.tool()
def check_compliance_risks(topic: str) -> str:
    return json.dumps(lookup_compliance(topic))


if __name__ == "__main__":
    mcp.run(transport="stdio")
