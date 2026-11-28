from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/research_d6/p3_g1c"))

from evaluate_g1c import evaluate_binary_fixture
from g1c_metrics import average_precision, roc_auc


class G1CSyntheticNegativeControl(unittest.TestCase):
    @staticmethod
    def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_stage_a_and_b_predictors_have_no_annotation_path(self):
        for name in ("stage_a_predict.py", "stage_b_predict.py"):
            source = (ROOT / "scripts/research_d6/p3_g1c" / name).read_text(encoding="utf-8")
            for forbidden in ("annotations.csv", "source_g1b/D-eval", "image_mapping.csv"):
                self.assertNotIn(forbidden, source)

    def test_synthetic_stage_a_truth_isolation_and_evaluator_negative_control(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            g1a = root / "synthetic_g1a"
            (g1a / "history").mkdir(parents=True)
            replay_dir = root / "synthetic_replay"
            replay_dir.mkdir()
            run = root / "synthetic_run"
            run.mkdir()
            feature_manifest = root / "outputs/research_d6/p2/e2a1/dinov2/feature_manifest.csv"
            feature_manifest.parent.mkdir(parents=True)
            input_manifest = root / "outputs/research_d6/p2/e2a1/registered_input_manifest.csv"
            input_manifest.parent.mkdir(parents=True, exist_ok=True)
            feature_manifest.write_text("image_id\nSYNTHETIC\n", encoding="utf-8")
            input_manifest.write_text("image_id\nSYNTHETIC\n", encoding="utf-8")

            anchor_ids = [f"OLD{i}" for i in range(5)]
            anchor_labels = [1, 0, 0, 1, 0]
            roles = []
            for i in range(120):
                roles.append({"opaque_image_id": f"IMAGE{i:03d}", "opaque_group_id": f"GROUP{i // 2:03d}",
                    "product_slot": str(i // 20 + 1),
                    "study_role": "P3_G1A_D_EVAL" if i >= 40 else "P3_G1A_D_CAL",
                    "candidate_kind": "REPRESENTATIVE_CANDIDATE" if i % 2 == 0 else "STRESS_POOL_CANDIDATE",
                    "view": f"C{i % 5 + 1}"})
            role_fields = list(roles[0])
            self.write_csv(g1a / "development_roles.csv", roles, role_fields)
            score_rows = []
            for i in range(216):
                row = roles[i] if i < 120 else {"opaque_image_id": f"EXTRA{i:03d}",
                    "opaque_group_id": f"EXTRAG{i:03d}", "product_slot": str(i % 6 + 1),
                    "study_role": "P3_G1A_D_CAL", "candidate_kind": "STRESS_POOL_CANDIDATE", "view": "C1"}
                logit = [-1.0, -0.5, 0.5, 1.0][i] if i < 4 else (0.25 if i % 2 else -0.25)
                score_rows.append({**row, "h_logit": logit, "h_prediction": int(logit >= 0),
                    "global_anchor_id": anchor_ids[0], "global_anchor_event": 1,
                    "global_distance": 0.1, "mixed_anchor_id": anchor_ids[1],
                    "mixed_anchor_event": 2, "mixed_distance": 0.2})
            score_fields = list(score_rows[0])
            self.write_csv(g1a / "unlabeled_scores.csv", score_rows, score_fields)

            theta = np.asarray([0.25], dtype=np.float64)
            np.save(g1a / "history/h12_theta.npy", theta, allow_pickle=False)
            theta_sha = hashlib.sha256(np.ascontiguousarray(theta, dtype=np.float64).tobytes()).hexdigest()
            np.savez_compressed(g1a / "history/anchor_features.npz",
                image_ids=np.asarray(anchor_ids), event_indices=np.asarray([1, 2, 3, 4, 5], dtype=np.int64))
            feature_sha = hashlib.sha256(feature_manifest.read_bytes()).hexdigest()
            (g1a / "history/history_validation.json").write_text(json.dumps({
                "status": "PASS", "checkpoint": 12, "h12_state_npz_sha256": "a" * 64,
                "h12_theta_sha256": theta_sha, "feature_manifest_sha256": feature_sha,
                "new_attribute_labels_read": False, "protected_storage_accessed": False,
                "historical_anchor_count": 5, "anchor_positive": 2, "anchor_negative": 3,
                "anchor_pre_reveal_checks": [{"opaque_image_id": x} for x in anchor_ids]},
                sort_keys=True), encoding="utf-8")
            old_events = []
            for i in range(1, 13):
                write = int(i <= 5)
                old_events.append({"protocol": "X", "event_index": i,
                    "query_score_before_reveal": i - 6.5, "write_anchor": write,
                    "image_id": anchor_ids[i - 1] if write else f"SKIP{i}",
                    "label": anchor_labels[i - 1] if write else 0})
            self.write_csv(replay_dir / "event_anchors.csv", old_events, list(old_events[0]))

            truth_a, truth_b = [0, 0, 1, 1], [1, 0, 1, 1]
            truth_a_path, truth_b_path = root / "synthetic_truth_a.csv", root / "synthetic_truth_b.csv"
            for path, truth in ((truth_a_path, truth_a), (truth_b_path, truth_b)):
                self.write_csv(path, [{"opaque_image_id": f"IMAGE{i:03d}", "y": y}
                                      for i, y in enumerate(truth)], ["opaque_image_id", "y"])

            roles_sha = hashlib.sha256((g1a / "development_roles.csv").read_bytes()).hexdigest()
            scores_sha = hashlib.sha256((g1a / "unlabeled_scores.csv").read_bytes()).hexdigest()
            input_sha = hashlib.sha256(input_manifest.read_bytes()).hexdigest()
            code = "\n".join([
                "import json,sys",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(ROOT / 'scripts/research_d6/p3_g1c')!r})",
                "import stage_a_predict as m",
                "c=json.loads(sys.stdin.read())",
                "m.ROOT=Path(c['root']); m.G1A=Path(c['g1a']); m.REPLAY=Path(c['replay']); m.RUN=Path(c['run'])",
                "m.EXPECTED_ROLES_SHA=c['roles_sha']; m.EXPECTED_SCORES_SHA=c['scores_sha']",
                "m.EXPECTED_H12_THETA=c['theta_sha']; m.EXPECTED_FEATURE_MANIFEST=c['feature_sha']",
                "m.EXPECTED_INPUT_MANIFEST=c['input_sha']; m.EXPECTED_H12_STATE='a'*64",
                "blocked={str(Path(x).resolve()) for x in c['truth_paths']}",
                "attempts=[]",
                "def guard(event,args):",
                "    if event=='open' and args:",
                "        try: candidate=str(Path(args[0]).resolve())",
                "        except (TypeError,ValueError): return",
                "        if candidate in blocked:",
                "            attempts.append(candidate)",
                "            raise PermissionError('SYNTHETIC_TRUTH_ACCESS_BLOCKED')",
                "sys.addaudithook(guard)",
                "m.run()",
                "assert not attempts",
            ])
            config = {"root": str(root), "g1a": str(g1a), "replay": str(replay_dir), "run": str(run),
                "roles_sha": roles_sha, "scores_sha": scores_sha, "theta_sha": theta_sha,
                "feature_sha": feature_sha, "input_sha": input_sha,
                "truth_paths": [str(truth_a_path.resolve()), str(truth_b_path.resolve())]}
            proc = subprocess.run([sys.executable, "-c", code], input=json.dumps(config),
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            stage_a_path = run / "stage_a_predictions.csv"
            before = stage_a_path.read_bytes()
            before_sha = hashlib.sha256(before).hexdigest()
            with stage_a_path.open(encoding="utf-8", newline="") as f:
                stage_a_rows = list(csv.DictReader(f))
            predictions = [int(r["h12_prediction"]) for r in stage_a_rows[:4]]
            metrics_a = evaluate_binary_fixture(predictions, truth_a)
            metrics_b = evaluate_binary_fixture(predictions, truth_b)
            after = stage_a_path.read_bytes()
            after_sha = hashlib.sha256(after).hexdigest()

        self.assertEqual(predictions, [0, 0, 1, 1])
        self.assertEqual(before, after)
        self.assertEqual(before_sha, after_sha)
        self.assertEqual(metrics_a["accuracy"], 1.0)
        self.assertEqual(metrics_b["accuracy"], 0.75)
        self.assertNotEqual(metrics_a["confusion"], metrics_b["confusion"])

    def test_rank_metrics_ties_are_stable(self):
        self.assertEqual(average_precision([0.5, 0.5], [1, 0]), 0.5)
        self.assertEqual(roc_auc([0.5, 0.5], [1, 0]), 0.5)


if __name__ == "__main__":
    unittest.main()
