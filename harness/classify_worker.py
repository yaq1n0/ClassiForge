"""Runs one classifier folder in its own process. Started by harness/runner.py; never by hand.

Usage: python -I classify_worker.py <classifier_dir> <trusted_meter_client.py> <concurrency> <attempt>
stdin: JSONL cases {"id", "input"} (inputs only, random ids; labels never reach this process)
stdout: JSONL {"id", "label"} or {"id", "error"}, one per case, as they finish.

While ``classify`` runs for a case, the trusted meter client tags its calls with the attempt and
case id, so evaluation can count only the calls of each case's final attempt.
"""
import importlib.util
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor


def main() -> None:
    folder, client_path, conc = sys.argv[1], sys.argv[2], int(sys.argv[3])
    attempt = sys.argv[4] if len(sys.argv) > 4 else ""
    # The trusted meter client wins over any copy inside the classifier folder.
    spec = importlib.util.spec_from_file_location("meter_client", client_path)
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    sys.modules["meter_client"] = mc
    sys.path.insert(0, folder)
    os.chdir(folder)
    real_stdout = sys.stdout
    sys.stdout = sys.stderr          # classifier prints must not corrupt the result stream
    import classify as clf           # noqa: E402

    lock = threading.Lock()

    def one(case: dict) -> None:
        mc._tag.attempt, mc._tag.case = attempt, case["id"]
        try:
            out = {"id": case["id"], "label": str(clf.classify({"id": case["id"], "input": case["input"]}))}
        except Exception as e:  # noqa: BLE001
            out = {"id": case["id"], "error": f"{type(e).__name__}: {e}"[:500],
                   "trace": traceback.format_exc()[-1500:]}
        with lock:
            real_stdout.write(json.dumps(out) + "\n")
            real_stdout.flush()

    cases = [json.loads(l) for l in sys.stdin if l.strip()]
    with ThreadPoolExecutor(max_workers=max(1, conc)) as ex:
        list(ex.map(one, cases))


if __name__ == "__main__":
    main()
