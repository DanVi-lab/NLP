"""Compare token-level Partition SHAP for the three selected test checkpoints."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_test_suite import SPECS, matches_spec, read_json


MODELS = ("e1", "e2", "e3_gated_positive")
RUN_PATHS = {
    "e1": "E1_paper_s1/seed_42_20261219_182738_413914",
    "e2": "E2_paper_s1/seed_42_20261218_105724_787091",
    "e3_gated_positive": (
        "E3_v2_paper_s1/head_20261219_121641_246890/runs/gated_seed_42"
    ),
}
TEST_RESULTS = (
    "artifacts/kaggle_outputs/notebook5f16529dd0/test_results/"
    "seed_42_20261220_092344_958440"
)
PILOT_TARGETS = {
    ("14132", "curiosity"): "pilot_agreement",
    ("3894", "curiosity"): "pilot_disagreement",
    ("3894", "love"): "pilot_second_label",
}
CASES_PER_GROUP = 6
ROOT = Path(__file__).resolve().parents[1]


class TruncatedTokenizer:
    """Expose the evaluation token limit to SHAP before masking."""

    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, text, **kwargs):
        return self.tokenizer(
            text, truncation=True, max_length=self.max_length, **kwargs
        )


def load_rows(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                sample_id = str(row["id"])
                if sample_id in rows:
                    raise ValueError(f"Duplicate sample ID {sample_id} in {path}")
                rows[sample_id] = row
    return rows


def select_cases(test_rows, predictions, mapping):
    """Select four groups of distinct test samples using frozen predictions."""
    groups = {
        "all_correct": [],
        "false_positive_disagreement": [],
        "false_negative_disagreement": [],
        "multilabel": [],
    }
    for sample_id, row in test_rows.items():
        gold = row["labels"]
        saved = [predictions[name][sample_id] for name in MODELS]
        if any(result["labels"] != gold for result in saved):
            raise ValueError(f"Test labels differ for sample {sample_id}")
        decisions = [result["predictions"] for result in saved]
        all_correct = all(decision == gold for decision in decisions)
        gold_labels = [label for label, index in mapping.items() if gold[index]]
        for label, index in mapping.items():
            votes = sum(decision[index] for decision in decisions)
            target = (sample_id, (label,))
            if gold[index] and all_correct:
                groups["all_correct"].append(target)
            if 0 < votes < len(MODELS):
                group = "false_negative_disagreement" if gold[index] else "false_positive_disagreement"
                groups[group].append(target)
        if len(gold_labels) > 1:
            groups["multilabel"].append((sample_id, tuple(gold_labels)))

    selected = {}
    used_samples = set()
    for group, candidates in groups.items():
        used_labels = set()
        for _ in range(CASES_PER_GROUP):
            available = [case for case in candidates if case[0] not in used_samples]
            if not available:
                raise ValueError(f"Fewer than {CASES_PER_GROUP} unused test samples for {group}")
            # Prefer labels that have yet to appear in this group. Break ties by test order.
            sample_id, labels = min(available, key=lambda case: len(used_labels.intersection(case[1])))
            used_samples.add(sample_id)
            used_labels.update(labels)
            selected.update({(sample_id, label): group for label in labels})
    return selected


def prepare_run(name, run, results, manifest, mapping, source, temporary):
    from vigoemotions_classifications.paper_s1.preprocessing import sha256_file
    from vigoemotions_classifications.paper_s1.sweep import checked_path, restore_run

    spec = next(spec for spec in SPECS if spec["name"] == name)
    config = read_json(run / "config.json")
    if not matches_spec(config, spec, seed=42):
        raise ValueError(f"{name} does not match the selected test configuration: {run}")
    if read_json(run / "data_manifest.json") != manifest:
        raise ValueError(f"Test data differs from the training manifest for {name}")
    if read_json(run / "label_mapping.json") != mapping:
        raise ValueError(f"Label mapping differs for {name}")

    checkpoint = read_json(results / "checkpoint.json")
    if (
        checkpoint["sha256"] != sha256_file(run / "best_model.pt")
        or checkpoint["test_data_sha256"] != manifest["files_sha256"]["test.jsonl"]
        or checkpoint["threshold"] != config["threshold"]
    ):
        raise ValueError(f"Checkpoint or test data differs from saved predictions for {name}")

    if (run / "export_manifest.json").is_file():
        run = restore_run(run, temporary / name, repo_root=source)
    else:
        for relative, expected in read_json(run / "code_sha256.json").items():
            if sha256_file(checked_path(source, relative)) != expected:
                raise ValueError(f"Source differs from training for {name}: {relative}")
    return run, config, checkpoint


def explain_model(name, run, config, predictions, samples, mapping, cases, args, output):
    import numpy as np
    import shap
    import torch
    from transformers import AutoTokenizer

    from vigoemotions_classifications.paper_s1.model import build_model

    tokenizer = AutoTokenizer.from_pretrained(
        config["backbone"], revision=config["model_revision"], use_fast=False
    )
    if tokenizer.is_fast or tokenizer.mask_token_id is None:
        raise ValueError("SHAP needs the slow ViSoBERT tokenizer with a mask token")

    max_length = config["max_length"]
    masker = shap.maskers.Text(
        TruncatedTokenizer(tokenizer, max_length),
        mask_token=tokenizer.mask_token_id,
        collapse_mask_token=False,
        output_type="token_ids",
    )
    model = build_model(config, mapping=mapping, base_dir=run)
    state = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    del state
    model.to(args.device).eval()

    @torch.inference_mode()
    def infer(token_ids):
        batch = tokenizer.pad(
            {"input_ids": np.asarray(token_ids).tolist()},
            padding="max_length",
            max_length=max_length,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(args.device)
        return model(batch["input_ids"], batch["attention_mask"]).cpu()

    summaries = []
    for sample_index, (row, labels) in enumerate(samples, start=1):
        sample_id = str(row["id"])
        model_text = row["model_text"]
        target_ids = [mapping[label] for label in labels]
        print(f"{name} [{sample_index}/{len(samples)}] {sample_id}: {', '.join(labels)}", flush=True)

        def predict(token_ids):
            return infer(token_ids).numpy()[:, target_ids]

        full_ids = masker(True, model_text)[0]
        evaluation = tokenizer(
            model_text, truncation=True, max_length=max_length, padding="max_length"
        )
        padding = max_length - full_ids.shape[1]
        np.testing.assert_array_equal(
            np.pad(full_ids[0], (0, padding), constant_values=tokenizer.pad_token_id),
            evaluation["input_ids"],
            err_msg=f"Unmasked SHAP input differs from the test tokenizer for {sample_id}",
        )
        logits = infer(full_ids)[0]
        probabilities = logits.sigmoid().numpy()
        saved = predictions[sample_id]
        if saved["labels"] != row["labels"]:
            raise ValueError(f"Test labels differ for sample {sample_id}")
        np.testing.assert_allclose(
            probabilities, saved["probabilities"], atol=1e-4, rtol=1e-4,
            err_msg=f"Saved test probabilities differ for {name}, sample {sample_id}",
        )

        explainer = shap.Explainer(predict, masker, algorithm="partition", output_names=labels)
        values = explainer(
            [model_text], max_evals=args.max_evals, batch_size=args.batch_size, silent=True
        )
        for column, (label, target_id) in enumerate(zip(labels, target_ids)):
            explanation = values[0, :, column]
            base = float(explanation.base_values)
            logit = float(logits[target_id])
            attribution = float(explanation.values.sum())
            np.testing.assert_allclose(base + attribution, logit, atol=1e-4, rtol=1e-4)

            plot = f"{sample_index:02d}_{label}_{name}.html"
            (output / plot).write_text(
                shap.plots.text(explanation, display=False), encoding="utf-8"
            )
            summaries.append({
                "sample_id": sample_id,
                "label": label,
                "case_group": cases[(sample_id, label)],
                "model": name,
                "model_text": model_text,
                "gold": row["labels"][target_id],
                "predicted": int(probabilities[target_id] >= config["threshold"]),
                "probability": float(probabilities[target_id]),
                "logit": logit,
                "base_logit": base,
                "shap_sum": attribution,
                "plot": plot,
                "tokens": [
                    {"position": index, "segment": str(segment), "shap": float(value)}
                    for index, (segment, value) in enumerate(
                        zip(explanation.data, explanation.values)
                    )
                ],
            })
        print(f"{name} — {sample_id}: {', '.join(labels)}", flush=True)
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-source", type=Path, default=ROOT)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "artifacts/experiments")
    parser.add_argument("--run", action="append", nargs=2, metavar=("MODEL", "RUN_DIR"), default=[])
    parser.add_argument("--test-results", type=Path, default=ROOT / TEST_RESULTS)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target", action="append", nargs=2, metavar=("TEST_ID", "LABEL"))
    selection.add_argument("--suite", action="store_true",
                           help="Explain 24 test samples from four prediction groups.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-evals", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.max_evals < 2 or args.batch_size < 1:
        parser.error("Use --max-evals >= 2 and --batch-size >= 1")
    args.runs = {name: Path(path) for name, path in args.run}
    if len(args.runs) != len(args.run) or args.runs.keys() - set(MODELS):
        parser.error("Use --run once per model: e1, e2, or e3_gated_positive")
    return args


def main():
    args = parse_args()
    source = args.training_source.resolve()
    sys.path.insert(0, str(source / "src"))
    import shap
    import torch
    from vigoemotions_classifications.paper_s1.preprocessing import verify_data

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Enable a GPU or use --device cpu.")

    manifest = verify_data(args.data_dir)
    mapping = read_json(args.data_dir / "label_mapping.json")
    test_rows = load_rows(args.data_dir / "test.jsonl")
    summaries, checkpoints = [], {}
    with TemporaryDirectory(prefix="vigoemotions-shap-") as temporary:
        temporary = Path(temporary)
        prepared = {}
        for name in MODELS:
            results = args.test_results / name
            run_dir = args.runs.get(name, args.runs_root / RUN_PATHS[name])
            run, config, checkpoint = prepare_run(
                name, run_dir, results, manifest, mapping, source, temporary
            )
            checkpoints[name] = checkpoint["sha256"]
            prepared[name] = (run, config, load_rows(results / "test_predictions.jsonl"))

        tokenizer_keys = ("backbone", "model_revision", "max_length", "tokenizer_use_fast")
        tokenizer_settings = {
            tuple(config[key] for key in tokenizer_keys) for _, config, _ in prepared.values()
        }
        if len(tokenizer_settings) != 1:
            raise ValueError("All checkpoints must use the same tokenizer settings")
        cases = PILOT_TARGETS
        if args.suite:
            cases = select_cases(test_rows, {name: item[2] for name, item in prepared.items()}, mapping)
        elif args.target:
            cases = {(sample_id, label): "manual" for sample_id, label in args.target}
        targets = {}
        for sample_id, label in cases:
            if sample_id not in test_rows or label not in mapping:
                raise ValueError(f"Unknown test ID or label: {sample_id}, {label}")
            targets.setdefault(sample_id, []).append(label)
        samples = [(test_rows[sample_id], labels) for sample_id, labels in targets.items()]

        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, (run, config, predictions) in prepared.items():
            summaries.extend(
                explain_model(name, run, config, predictions, samples, mapping,
                              cases, args, args.output_dir)
            )

    summaries.sort(key=lambda row: (row["sample_id"], row["label"], MODELS.index(row["model"])))
    report = {
        "algorithm": "partition",
        "units": "logit",
        "mask": "visobert_mask_token_id",
        "max_evals": args.max_evals,
        "batch_size": args.batch_size,
        "device": args.device,
        "shap_version": shap.__version__,
        "tokenizer": dict(zip(tokenizer_keys, next(iter(tokenizer_settings)))),
        "test_sha256": manifest["files_sha256"]["test.jsonl"],
        "checkpoint_sha256": checkpoints,
        "explanations": summaries,
    }
    (args.output_dir / "shap_values.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    csv_rows = [{key: value for key, value in row.items() if key != "tokens"} for row in summaries]
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


if __name__ == "__main__":
    main()
