"""Small real API protocol probes with a durable, cumulative USD reservation ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from filelock import FileLock
from langchain_core.messages import HumanMessage

from agent.config import Settings
from agent.context.tokenizer import official_counter
from agent.llm.deepseek_client import DeepSeekClient
from agent.llm.requests import request_payload


def probe(batch: str, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    ledger = directory / "live-ledger.json"
    with FileLock(str(directory / "live-ledger.lock"), timeout=0):
        records = json.loads(ledger.read_text("utf-8")) if ledger.exists() else []
        settings = Settings(
            llm_max_retries=0,
            max_tokens=256,
            thinking=False,
            context_tokenizer_dir=Path(".aca/tokenizers/v41").resolve(),
        )
        client = DeepSeekClient(settings)
        counter = official_counter(settings.context_tokenizer_dir)
        for schema in (
            None,
            {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        ):
            messages = [HumanMessage(content="Return true for ok." if schema else "Reply only OK.")]
            payload = request_payload(
                system="Follow the requested output format.",
                messages=messages,
                model=settings.model,
                max_tokens=256,
                thinking=False,
                schema=schema,
                schema_name="probe",
            )
            count = counter.count(payload)
            # Peak Flash rates, plus a conservative hidden-input allowance.
            reserve = ((count + 4096) * 0.30 + 256 * 1.20) / 1_000_000
            batch_limit = {"B": 1.0, "C": 3.0, "D": 1.0}[batch]
            if (
                sum(r["charge"] for r in records) + reserve > 5.0
                or sum(r["charge"] for r in records if r["batch"] == batch) + reserve > batch_limit
            ):
                raise RuntimeError("real evaluation budget exhausted")
            record = {
                "batch": batch,
                "protocol": "responses" if schema else "chat",
                "charge": reserve,
                "reserved": reserve,
                "status": "pending",
                "count": count,
            }
            records.append(record)

            def save():
                temporary = ledger.with_suffix(".tmp")
                temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
                temporary.replace(ledger)

            save()
            try:
                if schema:
                    response = client.complete_structured(
                        system=payload["instructions"],
                        messages=messages,
                        schema_name="probe",
                        schema=schema,
                    )
                else:
                    response = client.complete(
                        system="Follow the requested output format.", messages=messages
                    )
            except Exception as exc:
                record.update(status="failed_reserved", error_type=type(exc).__name__)
                save()
                raise
            record.update(
                status="completed",
                charge=response.usage.usd,
                actual_input=response.usage.input_tokens + response.usage.cache_read_tokens,
                usage=response.usage.model_dump(),
                stop_reason=response.stop_reason,
                context_measure=response.context_measure,
                duration_ms=response.duration_ms,
            )
            save()
        return {
            "batch": batch,
            "ledger": str(ledger),
            "charged_usd": sum(r["charge"] for r in records),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["B", "C", "D"], required=True)
    parser.add_argument("--directory", type=Path, default=Path(".aca/context-evaluation"))
    args = parser.parse_args()
    print(json.dumps(probe(args.batch, args.directory)))
