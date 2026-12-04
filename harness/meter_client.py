"""Client for the ClassiForge meter. Stdlib only; copied into every sandbox and classifier folder.

The ONLY way a classifier may call a model at decision time. Holds no keys: it talks to the
harness's local meter server, which picks the model, makes the call and records usage.

    import meter_client
    text = meter_client.haiku(system="You label ...", input=case["input"])
    answers = meter_client.jev(state=case["input"], questions={
        "is_prod": {"type": "noul", "instructions": "Does the action target production?"},
        "kind": {"type": "choice", "instructions": "What kind of action?",
                 "criteria": {"read": None, "write": None, "delete": None}},
    })
    answers["is_prod"]["noul"]       # probability in [0, 1]
    answers["kind"]["choice"]        # chosen label; also answers["kind"]["probabilities"]

The runtime LLM model is fixed by the harness (Haiku); you can't choose it.
Jev question types: "noul" (yes/no -> probability), "choice" (pick one criterion), "score"
(ordered rubric list -> expected score). Jev bills input tokens: the state plus every question
and its criteria, per request; batch your questions into one request per case.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


class MeterError(RuntimeError):
    pass


_tag = threading.local()    # set by the harness's worker at evaluation: which case a call is for


def _url() -> str:
    u = os.environ.get("CLASSIFORGE_METER_URL")
    if u:
        return u.rstrip("/")
    for d in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        f = d / "meter.json"
        if f.exists():
            return json.loads(f.read_text())["url"].rstrip("/")
    raise MeterError("meter URL unknown: CLASSIFORGE_METER_URL is unset and no meter.json found")


def _post(path: str, payload: dict, retries: int = 5) -> dict:
    data = json.dumps(payload).encode()
    for attempt in range(retries):
        headers = {"Content-Type": "application/json"}
        if getattr(_tag, "case", None):
            headers.update({"X-CF-Attempt": str(_tag.attempt), "X-CF-Case": str(_tag.case)})
        req = urllib.request.Request(_url() + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 502 and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise MeterError(f"meter {e.code}: {body}") from None
        except (urllib.error.URLError, ConnectionError, OSError, http.client.HTTPException) as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise MeterError(f"meter unreachable: {e}") from None
    raise MeterError("unreachable")


def haiku(system: str, input: str, model: str | None = None) -> str:
    """One runtime LLM call. Returns the model's text reply."""
    payload = {"system": system, "input": input}
    if model is not None:
        payload["model"] = model  # the meter rejects anything but the pinned runtime model
    return _post("/v1/haiku", payload)["text"]


def jev(state, questions: dict) -> dict:
    """One Jev decision-API request. Returns {question_name: answer_dict}."""
    return _post("/v1/jev", {"state": state, "questions": questions})["answers"]
