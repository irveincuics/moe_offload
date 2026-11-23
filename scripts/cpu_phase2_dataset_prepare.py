#!/usr/bin/env python3
"""Build the phase-2 prefetch workloads from the centralized dataset store."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


MT_IDS = (101, 102, 111, 112, 121, 122)
LONG_DATASETS = ("qasper", "qmsum", "gov_report", "repobench-p")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_workload(root):
    source = root / "frozen/public-mirror-v4-dev-12-sequences.json"
    data = json.loads(source.read_text())
    for request in data["requests"]:
        request["continuation_tokens"] = request["continuation_tokens"][:16]
    return data


def mt_workload(root):
    source = root / "source"
    questions = {row["question_id"]: row for row in read_jsonl(source / "mt_bench_questions.jsonl")}
    answers = {row["question_id"]: row for row in read_jsonl(source / "mt_bench_gpt4_answers.jsonl")}
    requests = []
    for question_id in MT_IDS:
        question = questions[question_id]
        answer = answers[question_id]["choices"][0]["turns"][0]
        prompt = "Continue the multi-turn conversation.\nUser: " + question["turns"][0]
        prompt += "\nAssistant: " + answer + "\nUser: " + question["turns"][1] + "\nAssistant:"
        requests.append({
            "id": f"mtbench_{question_id}",
            "domain": "dialogue",
            "source_category": question["category"],
            "source_id": str(question_id),
            "group": question["category"],
            "prefix": prompt,
            "body": "",
            "suffix": "",
            "dataset": "lm-sys/FastChat/MT-Bench",
            "source_split": "question",
        })
    return {"requests": requests}


def long_workload(root):
    archive = zipfile.ZipFile(root / "source/longbench-data.zip")
    requests = []
    for dataset in LONG_DATASETS:
        member = next(name for name in archive.namelist() if name.endswith("/" + dataset + ".jsonl"))
        row = json.loads(archive.read(member).splitlines()[0])
        if dataset in ("qmsum", "gov_report"):
            prefix = "Summarize the following long document.\nDocument:\n"
            suffix = "\nSummary:"
        elif dataset == "repobench-p":
            prefix = "Complete the code using the repository context.\nContext:\n"
            suffix = "\nCompletion:"
        else:
            prefix = "Answer the question using the long document.\nDocument:\n"
            suffix = "\nQuestion: " + row["input"] + "\nAnswer:"
        requests.append({
            "id": "longbench_" + dataset.replace("-", "_"),
            "domain": "long_context",
            "source_task": dataset,
            "source_id": row.get("_id", dataset + "-0"),
            "group": dataset,
            "prefix": prefix,
            "body": row["context"],
            "suffix": suffix,
            "dataset": "zai-org/LongBench/" + dataset,
            "source_split": "test",
        })
    return {"requests": requests}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/ssd/datasets"))
    args = parser.parse_args()
    root = args.root
    write(root / "suites/local-4domain-12.json", local_workload(root))
    write(root / "suites/mt-bench-multiturn-6.json", mt_workload(root))
    write(root / "suites/longbench-4.json", long_workload(root))
    expanded = local_workload(root)
    expanded["requests"] += json.loads((root / "frozen/mt-bench-multiturn-6/sequences.json").read_text())["requests"]
    expanded["requests"] += json.loads((root / "frozen/longbench-4/sequences.json").read_text())["requests"]
    write(root / "frozen/expanded-22-sequences.json", expanded)
    sources = {
        "mt_bench_questions.jsonl": "https://ghfast.top/https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl",
        "mt_bench_gpt4_answers.jsonl": "https://ghfast.top/https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/reference_answer/gpt-4.jsonl",
        "longbench-data.zip": "https://hf-mirror.com/datasets/zai-org/LongBench/resolve/main/data.zip",
    }
    manifest = {"download_policy": "domestic mirrors only", "sources": {}}
    for name, url in sources.items():
        path = root / "source" / name
        manifest["sources"][name] = {"mirror_url": url, "bytes": path.stat().st_size, "sha256": sha256(path)}
    for path in sorted((root / "suites").glob("*.json")):
        manifest.setdefault("suites", {})[path.name] = {
            "requests": len(json.loads(path.read_text())["requests"]),
            "sha256": sha256(path),
        }
    frozen = {
        "public-mirror-v4-dev-12": root / "frozen/public-mirror-v4-dev-12-sequences.json",
        "mt-bench-multiturn-6": root / "frozen/mt-bench-multiturn-6/sequences.json",
        "longbench-4": root / "frozen/longbench-4/sequences.json",
        "expanded-22": root / "frozen/expanded-22-sequences.json",
    }
    for name, path in frozen.items():
        data = json.loads(path.read_text())
        manifest.setdefault("frozen", {})[name] = {
            "requests": len(data["requests"]),
            "prompt_tokens": [len(request["prompt_tokens"]) for request in data["requests"]],
            "continuation_tokens": [len(request["continuation_tokens"]) for request in data["requests"]],
            "sha256": sha256(path),
        }
    write(root / "manifest.json", manifest)


if __name__ == "__main__":
    main()
