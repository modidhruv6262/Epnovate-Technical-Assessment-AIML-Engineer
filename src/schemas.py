from typing import List
from pydantic import BaseModel, Field


class NewsArticle(BaseModel):
    title: str = Field(..., description="Headline of the article")
    source: str = Field(..., description="Publisher or outlet name")
    url: str = Field(..., description="Link to the article")
    published_date: str = Field(..., description="Publication date")
    summary: str = Field(..., description="Short summary of the article")


class MarketBenchmark(BaseModel):
    topic: str
    enterprise_adoption_rate: float = Field(..., ge=0.0, le=100.0, description="Adoption % (0-100)")
    market_sentiment_score: float = Field(..., ge=-1.0, le=1.0, description="Sentiment (-1.0 to +1.0)")
    cost_index: float = Field(..., description="Cost index relative to baseline 100")
    growth_rate_yoy: float = Field(..., description="Year-over-year growth %")
    key_competitors: List[str] = Field(default_factory=list)


class ComplianceRisk(BaseModel):
    framework: str = Field(..., description="e.g., EU AI Act, GDPR, SOC 2")
    severity: str = Field(..., description="Low, Medium, High, or Critical")
    description: str = Field(..., description="Summary of the compliance concern")
    mitigation: str = Field(..., description="Recommended mitigation action")


class ComplianceReport(BaseModel):
    topic: str
    overall_risk_level: str = Field(..., description="Low, Medium, High, or Critical")
    compliance_score: float = Field(..., ge=0.0, le=100.0, description="Readiness score (0-100)")
    risks: List[ComplianceRisk] = Field(default_factory=list)
    audit_verdict: str = Field(..., description="Summary audit determination")


class Recommendation(BaseModel):
    priority: str = Field(..., description="e.g., High, Medium, Low")
    action: str = Field(..., description="Recommended action")
    timeframe: str = Field(..., description="Target execution window")
    expected_outcome: str = Field(..., description="Expected business benefit")


class SynthesizedReport(BaseModel):
    topic: str
    executive_summary: str = Field(..., description="Combined narrative of news and internal data")
    key_findings: List[str] = Field(default_factory=list)
    market_benchmark: MarketBenchmark
    compliance_report: ComplianceReport
    news_articles: List[NewsArticle] = Field(default_factory=list)
    recommendations: List[Recommendation] = Field(default_factory=list)
