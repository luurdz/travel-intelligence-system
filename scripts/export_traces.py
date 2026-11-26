"""Exporta de LangSmith las trazas raíz de los jobs (una por ejecución del grafo) a docs/evidence/langsmith_runs.json.

Uso: python scripts/export_traces.py [--limit 30]
"""

import argparse
import json
from pathlib import Path

from langsmith import Client

from travel_intelligence.observability import configure_tracing
from travel_intelligence.settings import get_settings

OUTPUT = Path("docs/evidence/langsmith_runs.json")


def main(limit: int) -> None:
    settings = get_settings()
    if not configure_tracing(settings):
        raise SystemExit("LangSmith tracing is not configured")
    client = Client()
    runs = client.list_runs(project_name=settings.langsmith_project, is_root=True, limit=limit)
    exported = []
    for run in runs:
        latency = (run.end_time - run.start_time).total_seconds() if run.end_time else None
        exported.append({
            "run_id": str(run.id),
            "name": run.name,
            "status": run.status,
            "start_time": run.start_time.isoformat(),
            "latency_seconds": round(latency, 1) if latency else None,
            "total_tokens": run.total_tokens,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "tags": run.tags,
            "metadata": {k: v for k, v in (run.extra or {}).get("metadata", {}).items() if k in ("job_id", "agency_id", "conversation_id", "prompt_version", "llm_model")},
            "error": run.error,
        })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(exported)} runs exported to {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=30)
    main(parser.parse_args().limit)
