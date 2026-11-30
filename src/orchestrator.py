from typing import List, Optional, TypedDict
from langgraph.graph import END, START, StateGraph

from src.schemas import ComplianceReport, MarketBenchmark, NewsArticle, SynthesizedReport
from src.tools import (
    check_compliance_risks,
    get_market_benchmark,
    render_pdf_report,
    scrape_news_articles,
    synthesize_insights,
)


class PipelineState(TypedDict, total=False):
    topic: str
    max_articles: int
    output_path: str
    news_articles: List[NewsArticle]
    market_benchmark: Optional[MarketBenchmark]
    compliance_report: Optional[ComplianceReport]
    synthesized_report: Optional[SynthesizedReport]
    pdf_path: str


def research_agent(state: PipelineState) -> dict:
    articles = scrape_news_articles(
        topic=state["topic"],
        max_articles=state.get("max_articles", 5),
    )
    return {"news_articles": articles}


def internal_data_agent(state: PipelineState) -> dict:
    topic = state["topic"]
    benchmark = get_market_benchmark(topic)
    compliance = check_compliance_risks(topic)
    return {
        "market_benchmark": benchmark,
        "compliance_report": compliance,
    }


def synthesis_agent(state: PipelineState) -> dict:
    report = synthesize_insights(
        news_articles=state["news_articles"],
        market_benchmark=state["market_benchmark"],
        compliance_report=state["compliance_report"],
        topic=state["topic"],
    )
    return {"synthesized_report": report}


def report_agent(state: PipelineState) -> dict:
    pdf_path = render_pdf_report(
        report=state["synthesized_report"],
        output_path=state.get("output_path", "output/market_intelligence_report.pdf"),
    )
    return {"pdf_path": pdf_path}


def build_pipeline_graph():
    graph = StateGraph(PipelineState)

    graph.add_node("research_agent", research_agent)
    graph.add_node("internal_data_agent", internal_data_agent)
    graph.add_node("synthesis_agent", synthesis_agent)
    graph.add_node("report_agent", report_agent)

    graph.add_edge(START, "research_agent")
    graph.add_edge(START, "internal_data_agent")

    graph.add_edge("research_agent", "synthesis_agent")
    graph.add_edge("internal_data_agent", "synthesis_agent")
    graph.add_edge("synthesis_agent", "report_agent")
    graph.add_edge("report_agent", END)

    return graph.compile()


class PipelineOrchestrator:
    def __init__(self):
        self.graph = build_pipeline_graph()

    def run(
        self,
        topic: str,
        max_articles: int = 5,
        output_path: str = "output/market_intelligence_report.pdf",
    ) -> PipelineState:
        return self.graph.invoke({
            "topic": topic,
            "max_articles": max_articles,
            "output_path": output_path,
        })
