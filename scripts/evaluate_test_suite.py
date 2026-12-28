"""Evaluate the seven frozen E1/E2/E3 configurations; keep notebook and Output small.

The orchestration script may come from a newer checkout. Model imports and E3
restoration always use the training commit recorded in the selected runs.
Only results and provenance are written to output_dir; all other files use /tmp.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPOSITORY_URL = "https://github.com/hnguyen-beo/ViGoEmotions-Classification.git"
SCRIPT = Path(__file__).resolve()

SPECS = [
    {"name": "e1", "title": "E1 Linear", "role": "main", "model_type": "linear"},
    {"name": "e2", "title": "E2 Semantic", "role": "main", "model_type": "label_semantic"},
    {"name": "e3_signed_residual", "title": "E3 Signed residual", "role": "ablation",
     "model_type": "correlation_semantic", "correlation_head": "embedding_residual",
     "correlation_graph": "signed", "correlation_alpha": 0.1},
    {"name": "e3_positive_residual", "title": "E3 Positive residual", "role": "ablation",
     "model_type": "correlation_semantic", "correlation_head": "embedding_residual",
     "correlation_graph": "positive", "correlation_alpha": 0.1,
     "preferred_run_basename": "positive_residual_seed_42"},
    {"name": "e3_topk_residual", "title": "E3 Top-k residual", "role": "ablation",
     "model_type": "correlation_semantic", "correlation_head": "embedding_residual",
     "correlation_graph": "positive_topk", "correlation_alpha": 0.1, "correlation_top_k": 3},
    {"name": "e3_gated_positive", "title": "E3 Gated positive", "role": "main",
     "model_type": "correlation_semantic", "correlation_head": "gated_logits",
     "correlation_graph": "positive", "correlation_alpha": 1.0},
    {"name": "e3_gated_shuffled", "title": "Gated graph xáo (đối chứng)", "role": "control",
     "model_type": "correlation_semantic", "correlation_head": "gated_logits",
     "correlation_graph": "shuffled_positive", "correlation_alpha": 1.0},
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches_spec(config, spec, seed):
    expected = {key: value for key, value in spec.items()
                if key not in ("name", "title", "role", "preferred_run_basename")}
    expected.update(seed=seed, threshold=0.5, epochs=12, num_labels=28, max_length=200)
    return all(config.get(key, "linear" if key == "model_type" else None) == value
               for key, value in expected.items())


def discover_runs(input_root, overrides=None, *, seed=42):
    overrides = overrides or {}
    names = {spec["name"] for spec in SPECS}
    if overrides.keys() - names:
        raise ValueError(f"Tên cấu hình không hợp lệ: {sorted(overrides.keys() - names)}")
    candidates = []
    for config_file in sorted(Path(input_root).rglob("config.json")):
        if (config_file.parent / "best_model.pt").is_file():
            try:
                candidates.append((config_file.parent, read_json(config_file)))
            except (ValueError, OSError):
                continue
    selected = []
    for spec in SPECS:
        explicit = overrides.get(spec["name"])
        choices = ([Path(explicit)] if explicit is not None else
                   [path for path, config in candidates if matches_spec(config, spec, seed)])
        if explicit is None and spec.get("preferred_run_basename"):
            preferred_name = spec["preferred_run_basename"].replace("seed_42", f"seed_{seed}")
            preferred = [path for path in choices if path.name == preferred_name]
            if preferred:
                choices = preferred
        if not choices:
            raise FileNotFoundError(f"Chưa tìm thấy {spec['title']}. Add Input hoặc đặt RUN_DIRS[{spec['name']!r}].")
        if len(choices) > 1:
            filenames = ("best_model.pt", "config.json", "data_manifest.json", "label_mapping.json",
                         "validation_metrics.json", "code_sha256.json")
            signatures = {tuple(file_sha256(path / name) for name in filenames) for path in choices}
            if len(signatures) != 1:
                locations = "\n".join(map(str, choices))
                raise ValueError(f"Có nhiều run khác nhau cho {spec['name']}; đặt RUN_DIRS rõ ràng:\n{locations}")
        run = sorted(choices)[0].resolve()
        if not matches_spec(read_json(run / "config.json"), spec, seed):
            raise ValueError(f"Run không đúng cấu hình đã chốt: {spec['name']} — {run}")
        commit = (run / "git_commit.txt").read_text(encoding="utf-8").strip()
        if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
            raise ValueError(f"git_commit.txt không hợp lệ: {run}")
        selected.append({**spec, "source_run": str(run), "repository_commit": commit})
        print(f"{spec['title']}: {run}", flush=True)
    if len({run["repository_commit"] for run in selected}) != 1:
        raise ValueError("Các run khác source commit. Dùng cùng bộ run đã đối chiếu.")
    return selected


def runtime_environment(workspace):
    workspace = Path(workspace).resolve()
    return dict(os.environ,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        UV_PROJECT_ENVIRONMENT=str(workspace / ".venv"),
        UV_CACHE_DIR=str(workspace / "cache/uv"),
        UV_PYTHON_INSTALL_DIR=str(workspace / "python"),
        HF_HOME=str(workspace / "cache/huggingface"),
        HF_HUB_CACHE=str(workspace / "cache/huggingface/hub"),
        XDG_CACHE_HOME=str(workspace / "cache"),
        MPLCONFIGDIR=str(workspace / "cache/matplotlib"),
        TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")


def run_worker(action, workspace, *, model=None):
    workspace = Path(workspace).resolve()
    command = [str(workspace / ".venv/bin/python"), "-B", str(SCRIPT), action,
               "--workspace", str(workspace), "--worker"]
    if model is not None:
        command += ["--model", model]
    subprocess.run(command, cwd=workspace / "source", env=runtime_environment(workspace), check=True)


def prepare(args):
    data = args.data_dir.resolve()
    missing = [name for name in ("train.jsonl", "validation.jsonl", "test.jsonl",
                                 "label_mapping.json", "manifest.json") if not (data / name).is_file()]
    if missing:
        raise FileNotFoundError(f"DATA_DIR thiếu {missing}: {data}")
    overrides = {}
    for override in args.run:
        name, separator, value = override.partition("=")
        if not separator or not value or name in overrides:
            raise ValueError("Dùng --run tên_cấu_hình=/đường/dẫn, mỗi tên một lần.")
        overrides[name] = Path(value)
    selected = discover_runs(args.input_root, overrides, seed=args.seed)
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    if (workspace / "evaluation_plan.json").exists():
        raise FileExistsError("Workspace đã có plan. Chạy lại cell cấu hình để tạo lượt mới.")
    plan = {"evaluation_id": workspace.name, "repository_url": REPOSITORY_URL,
            "repository_commit": selected[0]["repository_commit"], "seed": args.seed,
            "device": args.device, "data_dir": str(data), "output_dir": str(args.output_dir.resolve()),
            "runs": selected, "threshold": 0.5, "primary_e3": "e3_gated_positive",
            "selection": "validation_macro_f1", "orchestrator_sha256": file_sha256(SCRIPT)}
    repo = workspace / "source"
    env = runtime_environment(workspace)
    subprocess.run(["git", "init", "--quiet", str(repo)], env=env, check=True)
    subprocess.run(["git", "remote", "add", "origin", REPOSITORY_URL], cwd=repo, env=env, check=True)
    subprocess.run(["git", "fetch", "--depth", "1", "origin", plan["repository_commit"]],
                   cwd=repo, env=env, check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=repo, env=env, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir", "uv"],
                   cwd=workspace, env=env, check=True)
    subprocess.run([sys.executable, "-m", "uv", "sync", "--locked", "--python", "3.11",
                    "--project", str(repo)], cwd=workspace, env=env, check=True)
    write_json(workspace / "evaluation_plan.json", plan)
    run_worker("prepare", workspace)


def preflight(workspace):
    import platform

    repo = workspace / "source"
    sys.path.insert(0, str(repo / "src"))
    import torch
    from vigoemotions_classifications.paper_s1.preprocessing import sha256_file, verify_data
    from vigoemotions_classifications.paper_s1.sweep import checked_path, restore_run
    from vigoemotions_classifications.paper_s1.trainer import set_seed, reproducibility_settings

    plan_path = workspace / "evaluation_plan.json"
    prepared_path = workspace / "prepared_runs.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    data = Path(plan["data_dir"])
    set_seed(plan["seed"])
    if plan["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Hãy bật GPU T4 trên Kaggle hoặc đặt DEVICE='cpu'.")
    manifest = verify_data(data)
    mapping = json.loads((data / "label_mapping.json").read_text(encoding="utf-8"))
    if len(mapping) != 28:
        raise ValueError("Cần mapping đủ 28 nhãn của ViGoEmotions.")
    prepared = []
    for row in plan["runs"]:
        source = Path(row["source_run"])
        # Hash source được kiểm tra cho cả E1/E2 full run và E3 export.
        code_hashes = json.loads((source / "code_sha256.json").read_text(encoding="utf-8"))
        for relative, digest in code_hashes.items():
            if sha256_file(checked_path(repo, relative)) != digest:
                raise ValueError(f"Source khác training: {row['name']} — {relative}")
        if (source / "export_manifest.json").is_file():
            run = restore_run(source, prepared_path.parent / "restored" / row["name"], repo_root=repo)
        else:
            run = source
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        saved_manifest = json.loads((run / "data_manifest.json").read_text(encoding="utf-8"))
        saved_mapping = json.loads((run / "label_mapping.json").read_text(encoding="utf-8"))
        if saved_manifest != manifest or saved_mapping != mapping or config["threshold"] != 0.5:
            raise ValueError(f"Dữ liệu/mapping/protocol khác training: {row['name']}")
        validation = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8"))
        history = json.loads((run / "history.json").read_text(encoding="utf-8"))
        best = max(history, key=lambda epoch: epoch["macro_f1"])
        if (validation["split"] != "validation" or validation["threshold"] != 0.5
                or validation["best_epoch"] != best["epoch"]
                or validation["macro_f1"] != best["macro_f1"]):
            raise ValueError(f"Checkpoint selection khác validation history: {row['name']}")
        environment = json.loads((run / "environment.json").read_text(encoding="utf-8"))
        if environment.get("reproducibility") != reproducibility_settings():
            raise ValueError(f"Run không cùng protocol deterministic: {row['name']}")
        # Chỉ lưu digest để truy vết; không chép các file này sang Output.
        required = ["config.json", "best_model.pt", "pos_weight.json", "data_manifest.json",
                    "label_mapping.json", "validation_metrics.json", "code_sha256.json"]
        if row["model_type"] != "linear":
            required += [config[key] for key in ("embeddings_path", "descriptions_path", "sources_path")]
            required += ["embedding_provenance.json"]
            provenance = json.loads((run / "embedding_provenance.json").read_text(encoding="utf-8"))
            if sha256_file(run / config["embeddings_path"]) != provenance["artifact_sha256"]:
                raise ValueError(f"Embedding đã thay đổi: {row['name']}")
        if row["model_type"] == "correlation_semantic":
            required += [config["correlation_path"], config["correlation_sources_path"],
                         "correlation_provenance.json"]
            provenance = json.loads((run / "correlation_provenance.json").read_text(encoding="utf-8"))
            if sha256_file(run / config["correlation_path"]) != provenance["artifact_sha256"]:
                raise ValueError(f"Correlation đã thay đổi: {row['name']}")
        hashes = {name: sha256_file(run / name) for name in required}
        prepared.append({**row, "evaluation_run": str(run), "input_sha256": hashes,
                         "validation": validation})
        print(f"Đã kiểm tra {row['title']} — best epoch {validation['best_epoch']}", flush=True)

    report = {**plan, "runs": prepared,
              "data_manifest_sha256": sha256_file(data / "manifest.json"),
              "test_data_sha256": manifest["files_sha256"]["test.jsonl"],
              "label_mapping_sha256": sha256_file(data / "label_mapping.json"),
              "test_rows": manifest["splits"]["test"]["rows"],
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "cuda_runtime": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(plan["device"])
                                     if plan["device"].startswith("cuda") else None,
                              "reproducibility": reproducibility_settings(),
                              "uv_lock_sha256": sha256_file(repo / "uv.lock")}}
    prepared_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Sẵn sàng: {len(prepared)} cấu hình, {report['test_rows']} mẫu test.")


def evaluate_one(workspace, name):
    sys.path.insert(0, str(workspace / "source/src"))
    from vigoemotions_classifications.paper_s1.preprocessing import sha256_file
    from vigoemotions_classifications.paper_s1.trainer import evaluate_saved, set_seed

    prepared_path = workspace / "prepared_runs.json"
    report = json.loads(prepared_path.read_text(encoding="utf-8"))
    row = next(row for row in report["runs"] if row["name"] == name)
    run = Path(row["evaluation_run"])
    for relative, digest in row["input_sha256"].items():
        if sha256_file(run / relative) != digest:
            raise ValueError(f"Input thay đổi sau preflight: {name} — {relative}")
    set_seed(report["seed"])
    metrics = evaluate_saved(run, Path(report["data_dir"]), device=report["device"],
                             output_dir=Path(report["output_dir"]) / name)
    print(json.dumps({"model": name, **metrics}, ensure_ascii=False, indent=2), flush=True)


def summarize(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    report = json.loads((out / "evaluation_manifest.json").read_text(encoding="utf-8"))
    data = Path(report["data_dir"])
    truth = [json.loads(line) for line in (data / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = [(row["id"], row["labels"]) for row in truth]
    mapping = json.loads((data / "label_mapping.json").read_text(encoding="utf-8"))
    label_names = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
    rows, per_label = [], []
    for run in report["runs"]:
        folder = out / run["name"]
        metrics = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
        checkpoint = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
        predictions = [json.loads(line) for line in (folder / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        if (len(predictions) != report["test_rows"]
                or [(row["id"], row["labels"]) for row in predictions] != expected):
            raise ValueError(f"ID/nhãn/số mẫu test không khớp: {run['name']}")
        if (metrics["split"] != "test" or metrics["threshold"] != 0.5
                or metrics["best_epoch"] != run["validation"]["best_epoch"]
                or checkpoint["sha256"] != run["input_sha256"]["best_model.pt"]):
            raise ValueError(f"Kết quả không đúng checkpoint/protocol: {run['name']}")
        probabilities = np.asarray([row["probabilities"] for row in predictions])
        actual_predictions = np.asarray([row["predictions"] for row in predictions])
        if (probabilities.shape != (len(expected), len(mapping)) or not np.isfinite(probabilities).all()
                or ((probabilities < 0) | (probabilities > 1)).any()
                or not np.array_equal(actual_predictions, (probabilities >= 0.5).astype(int))):
            raise ValueError(f"Xác suất/predictions không hợp lệ: {run['name']}")
        row = {"model": run["name"], "title": run["title"], "role": run["role"],
               "seed": report["seed"], "num_test_samples": len(predictions), **metrics,
               "validation_macro_f1": run["validation"]["macro_f1"],
               "validation_micro_f1": run["validation"]["micro_f1"]}
        row["macro_f1_test_minus_validation"] = metrics["macro_f1"] - run["validation"]["macro_f1"]
        row["micro_f1_test_minus_validation"] = metrics["micro_f1"] - run["validation"]["micro_f1"]
        rows.append(row)
        label_rows = json.loads((folder / "per_label_test_metrics.json").read_text(encoding="utf-8"))
        if [item["label"] for item in label_rows] != label_names:
            raise ValueError(f"Thứ tự nhãn không khớp: {run['name']}")
        per_label.extend({"model": run["name"], **item} for item in label_rows)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(out / "test_comparison.csv", index=False)
    comparison[comparison["role"] == "main"].to_csv(out / "main_comparison.csv", index=False)
    comparison[comparison["model"] != "e1"].to_csv(out / "ablation_comparison.csv", index=False)
    labels = pd.DataFrame(per_label)
    labels.to_csv(out / "per_label_test_comparison.csv", index=False)
    wide = labels.pivot(index="label", columns="model", values="f1").reindex(
        index=label_names, columns=[row["model"] for row in rows])
    wide.to_csv(out / "per_label_f1.csv")
    wide.subtract(wide["e2"], axis=0).to_csv(out / "per_label_f1_delta_vs_e2.csv")

    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, metric, title in zip(axes, ("macro_f1", "micro_f1"), ("Macro-F1", "Micro-F1")):
        ax.bar(x - 0.18, comparison[f"validation_{metric}"] * 100, width=0.36, label="Validation")
        ax.bar(x + 0.18, comparison[metric] * 100, width=0.36, label="Test")
        ax.set_xticks(x, comparison["title"], rotation=35, ha="right")
        ax.set_ylabel("F1 (%)")
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.suptitle("Checkpoint chọn bằng validation — threshold 0,5 — seed " + str(report["seed"]))
    fig.tight_layout()
    fig.savefig(out / "validation_test_comparison.png", dpi=160)
    plt.close(fig)
    print(comparison[["title", "best_epoch", "macro_f1", "micro_f1", "weighted_f1"]].to_string(index=False))
    print("Đã lưu bảng tổng hợp và biểu đồ tại:", out)

def evaluate(workspace):
    report = read_json(workspace / "prepared_runs.json")
    out = Path(report["output_dir"])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output đã có dữ liệu: {out}. Chạy lại từ cell cấu hình để tạo lượt mới.")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "evaluation_manifest.json", report)
    for index, row in enumerate(report["runs"], start=1):
        print(f"\n[{index}/{len(report['runs'])}] {row['title']}", flush=True)
        run_worker("evaluate", workspace, model=row["name"])
    print("Hoàn tất đánh giá:", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate", "summarize"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    if args.worker:
        if args.action == "prepare":
            preflight(args.workspace)
        elif args.action == "evaluate":
            if not args.model:
                parser.error("Worker evaluate cần --model")
            evaluate_one(args.workspace, args.model)
        else:
            summarize(Path(read_json(args.workspace / "prepared_runs.json")["output_dir"]))
    elif args.action == "prepare":
        if args.data_dir is None or args.output_dir is None:
            parser.error("prepare cần --data-dir và --output-dir")
        prepare(args)
    elif args.action == "evaluate":
        evaluate(args.workspace)
    else:
        run_worker("summarize", args.workspace)


if __name__ == "__main__":
    main()
