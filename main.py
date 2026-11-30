import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.orchestrator import PipelineOrchestrator


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Market Intelligence PDF Generator")
    parser.add_argument("--topic", "-t", type=str, default="Enterprise Generative AI Adoption", help="Topic to research")
    parser.add_argument("--max-articles", "-n", type=int, default=5, help="Max news articles to fetch")
    parser.add_argument("--output", "-o", type=str, default="output/market_intelligence_report.pdf", help="Output PDF path")
    args = parser.parse_args()

    orchestrator = PipelineOrchestrator()
    result = orchestrator.run(
        topic=args.topic,
        max_articles=args.max_articles,
        output_path=args.output,
    )
    print(f"Report generated: {result['pdf_path']}")


if __name__ == "__main__":
    main()
