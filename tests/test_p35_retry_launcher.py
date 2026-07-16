from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import unittest

from keyframe.policy_suite import FROZEN_NON_ALL_FRAMES_POLICY_IDS, load_suite_config


REPO_ROOT = Path(__file__).resolve().parents[1]
RETRY_ID = "retry_20260716"
LAUNCHER = REPO_ROOT / "scripts" / f"run_p35_training_calibration_policy_suites_{RETRY_ID}.sh"
CONFIGS = (
    REPO_ROOT / "configs" / f"ua_detrac_dev_train_p35_training_calibration_{RETRY_ID}_policy_suite.json",
    REPO_ROOT / "configs" / f"imagenet_vid_train_p35_training_calibration_{RETRY_ID}_policy_suite.json",
)


class P35RetryLauncherTest(unittest.TestCase):
    def run_launcher_function(self, function: str, *, sty: str | None) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        if sty is None:
            environment.pop("STY", None)
        else:
            environment["STY"] = sty
        return subprocess.run(
            ["bash", "-c", 'source "$1"; "$2"', "test", str(LAUNCHER), function],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=environment,
        )

    def test_retry_configs_preserve_the_frozen_training_calibration_contract(self) -> None:
        expected = (
            ("ua_detrac", "dev_train", 66374),
            ("imagenet_vid", "train", 1122397),
        )
        for config_path, (dataset, split, row_count) in zip(CONFIGS, expected, strict=True):
            config = load_suite_config(config_path)
            self.assertEqual(config.suite_id, f"{dataset}_{split}_p35_training_calibration_{RETRY_ID}")
            self.assertEqual((config.dataset, config.split), (dataset, split))
            self.assertEqual(config.seed, 42)
            self.assertEqual(config.expected_row_count, row_count)
            self.assertEqual(tuple(spec.policy_id for spec in config.policies), FROZEN_NON_ALL_FRAMES_POLICY_IDS)
            self.assertEqual(config.output_dir.name, config.suite_id)

    def test_retry_configs_are_distinct_but_keep_original_manifest_contracts(self) -> None:
        for config_path in CONFIGS:
            retry = json.loads(config_path.read_text(encoding="utf-8"))
            original_path = config_path.with_name(config_path.name.replace(f"_{RETRY_ID}", ""))
            original = json.loads(original_path.read_text(encoding="utf-8"))
            for field in ("manifest", "image_root", "dataset", "split", "seed", "expected_manifest_sha256", "expected_row_count", "policies"):
                self.assertEqual(retry[field], original[field])
            self.assertNotEqual(retry["suite_id"], original["suite_id"])
            self.assertNotEqual(retry["output_dir"], original["output_dir"])

    def test_screen_command_requires_and_embeds_the_bound_commit(self) -> None:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        result = subprocess.run(
            [str(LAUNCHER), "--print-screen-command", "--expected-launch-commit", commit],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn(f"p35_kcal_keyframe_suites_{RETRY_ID}", result.stdout)
        self.assertIn("screen -L -Logfile", result.stdout)
        self.assertIn(f"p35_training_calibration_policy_suites_{RETRY_ID}.screen.log", result.stdout)
        self.assertIn("--run-foreground --expected-launch-commit", result.stdout)
        self.assertIn(commit, result.stdout)

    def test_foreground_accepts_only_its_own_screen_suffix(self) -> None:
        accepted = self.run_launcher_function(
            "require_foreground_screen", sty=f"12345.p35_kcal_keyframe_suites_{RETRY_ID}"
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        wrong = self.run_launcher_function("require_foreground_screen", sty="12345.some_other_screen")
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn("outside expected screen", wrong.stderr)

        missing = self.run_launcher_function("require_foreground_screen", sty=None)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("found <unset>", missing.stderr)

    def test_external_context_rejects_an_existing_retry_screen(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; retry_screen_exists() { return 0; }; require_no_retry_screen',
                "test",
                str(LAUNCHER),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing retry screen session", result.stderr)

    def test_launcher_rejects_missing_or_nonmatching_launch_commit(self) -> None:
        missing = subprocess.run([str(LAUNCHER), "--print-screen-command"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)
        mismatch = subprocess.run(
            [str(LAUNCHER), "--print-screen-command", "--expected-launch-commit", "0" * 40],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(mismatch.returncode, 0)
        self.assertIn("unexpected commit", mismatch.stderr)

    def test_launcher_preserves_failed_evidence_and_checks_hidden_retry_staging(self) -> None:
        source = LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("p35_training_calibration_policy_suites.log", source)
        self.assertIn(".ua_detrac_dev_train_p35_training_calibration.staging-2b9ee0cc2ef3403eb9bc18e60bda64fa", source)
        self.assertIn('"$repo_root/outputs"/.*"$retry_id"*', source)
        self.assertIn("old accepted-output collision", source)
        self.assertIn("failed_retry_launch_commit=\"1c46002085aa260336c1a89b3bec7654a567e22e\"", source)
        self.assertIn("launcher_exit_code=%s", source)


if __name__ == "__main__":
    unittest.main()
