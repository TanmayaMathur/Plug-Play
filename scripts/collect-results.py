"""Collect only sanitized result metadata and benchmark rows."""

import collections
import csv
import json
import math
import shutil
import statistics
from pathlib import Path
from xml.etree import ElementTree

from voice_agent.evaluation import csv_rows

cache = Path(".local")
root = Path.cwd()
results = []
doc = ElementTree.parse(cache / "pytest.xml")
for node in doc.findall(".//testcase"):
    if node.find("failure") is not None or node.find("error") is not None:
        status = "FAIL"
    elif node.find("skipped") is not None:
        status = "SKIPPED"
    else:
        status = "PASS"
    results.append({"suite": "pytest", "test": node.get("name"), "status": status, "detail": ""})

browser = json.loads((cache / "browser.log").read_text(encoding="utf-8-sig"))
results += [
    {"suite": "Chromium", "test": check, "status": "PASS", "detail": "local browser fixture"}
    for check in browser["checks"]
]
results += [
    {"suite": "gates", "test": item, "status": status, "detail": reason}
    for item, status, reason in (
        ("Live OpenRouter", "BLOCKED", "No newly authorized credentials"),
        ("Live Azure Speech", "BLOCKED", "No newly authorized credentials"),
        ("CUDA execution", "BLOCKED", "CPU lock; GPU not reserved exclusively"),
        ("Hindi real speech evaluation", "SKIPPED", "No validated Hindi fixture in this run"),
        ("Remote CI", "SKIPPED", "Local-only instruction"),
    )
]
csv_rows(root / "TEST_RESULTS.csv", results)
raw = []
groups = collections.defaultdict(list)
for directory in ("mock-benchmark", "whisper-benchmark"):
    with (cache / directory / "BENCHMARK_RESULTS.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            raw.append(row)
            group = groups[(row["mode"], row["phase"])]
            group.append(row)
csv_rows(root / "BENCHMARK_RESULTS.csv", raw)
aggregate = {}
for (mode, phase), group in groups.items():
    d = {"n": len(group), "successful": sum(row["status"] == "PASS" for row in group), "stages_ms": {}}
    for name in ("preprocess", "stt", "llm", "tts", "total"):
        x = sorted(float(i[name]) for i in group if i.get(name))
        if x:
            d["stages_ms"][name] = {
                "mean": round(statistics.mean(x), 3),
                "median": round(statistics.median(x), 3),
                "p95": x[math.ceil(0.95 * len(x)) - 1],
                "maximum": x[-1],
            }
    aggregate.setdefault(mode, {})[phase] = d
(root / "benchmark.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
shutil.copyfile(cache / "studio-mobile.png", root / "docs/studio-mobile.png")
print(
    json.dumps(
        {"tests": collections.Counter(r["status"] for r in results), "benchmarks": aggregate},
        ensure_ascii=True,
        indent=2,
    )
)
