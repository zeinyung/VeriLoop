"""Local-only browser fixture for the dashboard's real static assets.

Run from the repository root with ``.venv\\Scripts\\python.exe
tests/fixtures/dashboard_visual_server.py``. The stream is synthetic: this
fixture verifies rendering and token transport, not the agent's event source.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "server" / "static"
TOKEN = "visual-only-token"
RUN_ID = "visual-approval-memory"

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "model": "visual-fixture",
        "memory_backend": "synthetic",
        "index_backend": "synthetic",
        "llm_configured": True,
    }


@app.get("/api/runs")
def runs(authorization: str | None = Header(default=None)) -> dict[str, object]:
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid fixture token")
    return {
        "runs": [
            {
                "id": RUN_ID,
                "task": "Visual acceptance: approval and memory events",
                "status": "running",
                "created_at": time.time(),
            }
        ]
    }


@app.get("/api/metrics")
def metrics(authorization: str | None = Header(default=None)) -> dict[str, object]:
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid fixture token")
    return {
        "rollup": {
            "runs": 1,
            "success_rate": 0,
            "avg_iterations": 0,
            "tool_failure_rate": 0,
            "total_usd": 0,
        }
    }


def _websocket_token(protocols: list[str]) -> bool:
    if "aca.v1" not in protocols:
        return False
    for protocol in protocols:
        if not protocol.startswith("aca.bearer."):
            continue
        encoded = protocol.removeprefix("aca.bearer.")
        try:
            padding = "=" * (-len(encoded) % 4)
            return base64.urlsafe_b64decode(encoded + padding).decode("utf-8") == TOKEN
        except (ValueError, UnicodeDecodeError):
            return False
    return False


EVENTS = [
    (
        "approval.requested",
        {"tool": "write_file", "call_id": "call-approved", "reasons": ["workspace mutation"]},
    ),
    (
        "approval.resolved",
        {
            "tool": "write_file",
            "call_id": "call-approved",
            "decision": "approved",
            "reason": "reviewed",
        },
    ),
    (
        "approval.requested",
        {"tool": "execute_command", "call_id": "call-denied", "reasons": ["external command"]},
    ),
    (
        "approval.resolved",
        {
            "tool": "execute_command",
            "call_id": "call-denied",
            "decision": "rejected",
            "reason": "unsafe command",
        },
    ),
    ("memory.candidate", {"memory_id": "mem-candidate-01"}),
    ("memory.activated", {"memory_id": "mem-candidate-01"}),
    ("memory.candidate", {"memory_id": "mem-candidate-02"}),
    ("memory.rejected", {"memory_id": "mem-candidate-02", "reasons": ["unverified source"]}),
    (
        "verification.recorded",
        {
            "check_id": "required-tests",
            "status": "passed",
            "exit_code": 0,
            "evidence_id": "ev-passed",
            "sandbox": "docker",
            "files_digest": "digest-passed",
        },
    ),
    (
        "verification.recorded",
        {
            "check_id": "lint",
            "status": "failed",
            "exit_code": 1,
            "evidence_id": "ev-failed",
            "sandbox": "docker",
            "failure_signature": "lint-error",
            "files_digest": "digest-failed",
        },
    ),
    (
        "completion.decided",
        {
            "allowed": False,
            "status": "unverified",
            "rules": ["G2"],
            "reasons": ["lint failed"],
            "invalid_checks": ["lint"],
        },
    ),
]


@app.websocket("/ws/runs/{run_id}")
async def stream(websocket: WebSocket, run_id: str) -> None:
    protocols = [
        part.strip()
        for part in websocket.headers.get("sec-websocket-protocol", "").split(",")
    ]
    if run_id != RUN_ID or not _websocket_token(protocols):
        await websocket.close(code=1008)
        return
    await websocket.accept(subprotocol="aca.v1")
    for event_type, data in EVENTS:
        await websocket.send_json({"type": event_type, "data": data, "ts": time.time()})
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:  # Browser closes this read-only fixture stream.
        return


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
