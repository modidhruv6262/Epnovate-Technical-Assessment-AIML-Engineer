import os
import pytest
from pydantic import ValidationError

from src.orchestrator import PipelineOrchestrator
from src.schemas import ComplianceReport, MarketBenchmark, NewsArticle, SynthesizedReport
from src.tools import (
    check_compliance_risks,
    get_market_benchmark,
    render_pdf_report,
    scrape_news_articles,
    synthesize_insights,
)


def test_schema_validation():
    with pytest.raises(ValidationError):
        MarketBenchmark(
            topic="Test",
            enterprise_adoption_rate=150.0,
            market_sentiment_score=0.5,
            cost_index=100.0,
            growth_rate_yoy=10.0,
        )


def test_scrape_news_articles():
    articles = scrape_news_articles("Generative AI", max_articles=3)
    assert len(articles) == 3
    assert all(isinstance(a, NewsArticle) and a.title for a in articles)


def test_mcp_tools():
    bench = get_market_benchmark("Generative AI")
    assert isinstance(bench, MarketBenchmark)
    assert 0.0 <= bench.enterprise_adoption_rate <= 100.0

    comp = check_compliance_risks("Generative AI")
    assert isinstance(comp, ComplianceReport)
    assert len(comp.risks) > 0


def test_synthesize_and_render_pdf(tmp_path):
    articles = scrape_news_articles("Generative AI", max_articles=2)
    bench = get_market_benchmark("Generative AI")
    comp = check_compliance_risks("Generative AI")

    report = synthesize_insights(articles, bench, comp, "Generative AI")
    assert isinstance(report, SynthesizedReport)
    assert len(report.executive_summary) > 20
    assert len(report.recommendations) > 0

    pdf_file = render_pdf_report(report, output_path=str(tmp_path / "test.pdf"))
    assert os.path.exists(pdf_file)
    assert os.path.getsize(pdf_file) > 1000


def test_langgraph_orchestrator_end_to_end(tmp_path):
    orchestrator = PipelineOrchestrator()
    nodes = set(orchestrator.graph.get_graph().nodes.keys())
    assert {"research_agent", "internal_data_agent", "synthesis_agent", "report_agent"}.issubset(nodes)

    output_pdf = str(tmp_path / "report.pdf")
    result = orchestrator.run(topic="Agentic Workflows", max_articles=2, output_path=output_pdf)

    assert os.path.exists(result["pdf_path"])
    assert os.path.getsize(result["pdf_path"]) > 1000
    assert isinstance(result["synthesized_report"], SynthesizedReport)
