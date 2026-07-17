from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from keyframe.policy_suite import FROZEN_NON_ALL_FRAMES_POLICY_IDS, load_suite_config


REPO_ROOT = Path(__file__).resolve().parents[1]
PARALLEL_ID = "parallel_20260716"
LAUNCHER = REPO_ROOT / "scripts" / "run_p35_training_calibration_vid_parallel_20260716.sh"
CONFIG = REPO_ROOT / "configs" / f"imagenet_vid_train_p35_training_calibration_{PARALLEL_ID}_policy_suite.json"
SERIAL_RETRY_CONFIG = REPO_ROOT / "configs" / "imagenet_vid_train_p35_training_calibration_retry_20260716_policy_suite.json"
PARALLEL_R1_ID = "parallel_r1_20260716"
R1_LAUNCHER = REPO_ROOT / "scripts" / f"run_p35_training_calibration_vid_{PARALLEL_R1_ID}.sh"
R1_CONFIG = REPO_ROOT / "configs" / f"imagenet_vid_train_p35_training_calibration_{PARALLEL_R1_ID}_policy_suite.json"
PARALLEL_R2_ID = "parallel_r2_20260716"
R2_LAUNCHER = REPO_ROOT / "scripts" / f"run_p35_training_calibration_vid_{PARALLEL_R2_ID}.sh"
R2_CONFIG = REPO_ROOT / "configs" / f"imagenet_vid_train_p35_training_calibration_{PARALLEL_R2_ID}_policy_suite.json"
PARALLEL_R3_ID = "parallel_r3_resume_20260717"
R3_LAUNCHER = REPO_ROOT / "scripts" / f"run_p35_training_calibration_vid_{PARALLEL_R3_ID}.sh"
R3_CONFIG = REPO_ROOT / "configs" / f"imagenet_vid_train_p35_training_calibration_{PARALLEL_R3_ID}_policy_suite.json"


class P35VIDParallelLauncherTest(unittest.TestCase):
    def run_launcher_function(
        self,
        function: str,
        *,
        sty: str | None,
        launcher: Path = LAUNCHER,
    ) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        if sty is None:
            environment.pop("STY", None)
        else:
            environment["STY"] = sty
        return subprocess.run(
            ["bash", "-c", 'source "$1"; "$2"', "test", str(launcher), function],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=environment,
        )

    def test_parallel_config_preserves_vid_contract_with_parallel_gates(self) -> None:
        config = load_suite_config(CONFIG)
        self.assertEqual(config.suite_id, f"imagenet_vid_train_p35_training_calibration_{PARALLEL_ID}")
        self.assertEqual((config.dataset, config.split), ("imagenet_vid", "train"))
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.expected_row_count, 1122397)
        self.assertEqual(config.expected_video_count, 3862)
        self.assertEqual(config.parallel_workers, 8)
        self.assertEqual(tuple(spec.policy_id for spec in config.policies), FROZEN_NON_ALL_FRAMES_POLICY_IDS)
        self.assertEqual(config.output_dir.name, config.suite_id)

    def test_parallel_config_is_provenance_distinct_from_serial_retry(self) -> None:
        parallel = json.loads(CONFIG.read_text(encoding="utf-8"))
        serial_retry = json.loads(SERIAL_RETRY_CONFIG.read_text(encoding="utf-8"))
        for field in ("manifest", "image_root", "dataset", "split", "seed", "expected_manifest_sha256", "expected_row_count", "policies"):
            self.assertEqual(parallel[field], serial_retry[field])
        self.assertEqual(parallel["parallel_workers"], 8)
        self.assertEqual(parallel["expected_video_count"], 3862)
        self.assertNotEqual(parallel["suite_id"], serial_retry["suite_id"])
        self.assertNotEqual(parallel["output_dir"], serial_retry["output_dir"])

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
        self.assertIn(f"p35_kcal_vid_{PARALLEL_ID}", result.stdout)
        self.assertIn("screen -L -Logfile", result.stdout)
        self.assertIn(f"p35_training_calibration_imagenet_vid_{PARALLEL_ID}.screen.log", result.stdout)
        self.assertIn("--run-foreground --expected-launch-commit", result.stdout)
        self.assertIn(commit, result.stdout)

    def test_foreground_accepts_only_its_own_screen_suffix(self) -> None:
        accepted = self.run_launcher_function("require_foreground_screen", sty=f"12345.p35_kcal_vid_{PARALLEL_ID}")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        wrong = self.run_launcher_function("require_foreground_screen", sty="12345.some_other_screen")
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn("outside expected screen", wrong.stderr)

        missing = self.run_launcher_function("require_foreground_screen", sty=None)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("found <unset>", missing.stderr)

    def test_external_context_rejects_an_existing_parallel_screen(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; parallel_screen_exists() { return 0; }; require_no_parallel_screen',
                "test",
                str(LAUNCHER),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing parallel VID screen session", result.stderr)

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

    def test_launcher_preserves_serial_retry_evidence_and_checks_parallel_namespace(self) -> None:
        source = LAUNCHER.read_text(encoding="utf-8")
        self.assertIn("p35_training_calibration_policy_suites_retry_20260716.log", source)
        self.assertIn("p35_training_calibration_policy_suites_retry_20260716.screen.log", source)
        self.assertIn("ua_detrac_dev_train_p35_training_calibration_retry_20260716", source)
        self.assertIn('"$repo_root/outputs"/.*"$parallel_id"*', source)
        self.assertIn("refusing old VID output collision", source)
        self.assertIn("keyframe.policy_suite_parallel_cli", source)
        self.assertIn("launcher_exit_code=%s", source)

    def test_r1_config_and_launcher_are_exact_but_provenance_distinct(self) -> None:
        parallel = json.loads(CONFIG.read_text(encoding="utf-8"))
        r1 = json.loads(R1_CONFIG.read_text(encoding="utf-8"))
        for field in (
            "manifest", "image_root", "dataset", "split", "seed", "expected_manifest_sha256",
            "expected_row_count", "expected_video_count", "parallel_workers", "policies",
        ):
            self.assertEqual(r1[field], parallel[field])
        self.assertEqual(r1["suite_id"], f"imagenet_vid_train_p35_training_calibration_{PARALLEL_R1_ID}")
        self.assertEqual(r1["output_dir"], f"outputs/{r1['suite_id']}")

        source = R1_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn('parallel_id="parallel_r1_20260716"', source)
        self.assertIn("p35_training_calibration_imagenet_vid_parallel_20260716.log", source)
        self.assertIn("p35_training_calibration_imagenet_vid_parallel_20260716.screen.log", source)
        self.assertIn("p35_training_calibration_policy_suites_retry_20260716.log", source)
        self.assertIn("ua_detrac_dev_train_p35_training_calibration_retry_20260716", source)
        self.assertIn("require_distinct_from_preserved_evidence", source)
        self.assertIn("refusing parallel VID R1 evidence collision", source)
        self.assertIn('keyframe.policy_suite_parallel_cli --config "$config_path" --workers 8', source)

    def test_r1_launcher_rejects_aliases_to_preserved_evidence(self) -> None:
        for body in (
            'log_path="$consumed_parallel_log_path"; require_distinct_from_preserved_evidence /tmp/new-output',
            'require_distinct_from_preserved_evidence "$accepted_ua_retry_output"',
        ):
            result = subprocess.run(
                ["bash", "-c", f'source "$1"; {body}', "test", str(R1_LAUNCHER)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("parallel VID R1 evidence collision", result.stderr)

    def test_r2_config_and_launcher_preserve_r1_contract_with_progress_logging(self) -> None:
        r1 = json.loads(R1_CONFIG.read_text(encoding="utf-8"))
        r2 = json.loads(R2_CONFIG.read_text(encoding="utf-8"))
        for field in (
            "manifest", "image_root", "dataset", "split", "seed", "expected_manifest_sha256",
            "expected_row_count", "expected_video_count", "parallel_workers", "policies",
        ):
            self.assertEqual(r2[field], r1[field])
        self.assertEqual(r2["suite_id"], f"imagenet_vid_train_p35_training_calibration_{PARALLEL_R2_ID}")
        self.assertEqual(r2["output_dir"], f"outputs/{r2['suite_id']}")

        source = R2_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn('parallel_id="parallel_r2_20260716"', source)
        self.assertIn("p35_training_calibration_policy_suites.log", source)
        self.assertIn(".ua_detrac_dev_train_p35_training_calibration.staging-2b9ee0cc2ef3403eb9bc18e60bda64fa", source)
        self.assertIn("p35_training_calibration_policy_suites_retry_20260716.log", source)
        self.assertIn("ua_detrac_dev_train_p35_training_calibration_retry_20260716", source)
        self.assertIn("p35_training_calibration_imagenet_vid_parallel_20260716.log", source)
        self.assertIn("p35_training_calibration_imagenet_vid_parallel_r1_20260716.log", source)
        self.assertIn("require_distinct_from_preserved_evidence", source)
        self.assertIn("refusing parallel VID R2 evidence collision", source)
        self.assertIn("uv run python -u -m keyframe.policy_suite_parallel_cli", source)
        self.assertIn("--workers 8 --progress-log-seconds 30", source)

    def test_r2_screen_command_requires_and_embeds_the_bound_commit(self) -> None:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        result = subprocess.run(
            [str(R2_LAUNCHER), "--print-screen-command", "--expected-launch-commit", commit],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn(f"p35_kcal_vid_{PARALLEL_R2_ID}", result.stdout)
        self.assertIn("screen -L -Logfile", result.stdout)
        self.assertIn(f"p35_training_calibration_imagenet_vid_{PARALLEL_R2_ID}.screen.log", result.stdout)
        self.assertIn("--run-foreground --expected-launch-commit", result.stdout)
        self.assertIn(commit, result.stdout)

    def test_r2_launcher_rejects_aliases_to_preserved_evidence(self) -> None:
        for body in (
            'log_path="$consumed_parallel_r1_log_path"; require_distinct_from_preserved_evidence /tmp/new-output',
            'screen_log_path="$serial_retry_screen_log_path"; require_distinct_from_preserved_evidence /tmp/new-output',
            'require_distinct_from_preserved_evidence "$accepted_ua_retry_output"',
            'require_distinct_from_preserved_evidence "$failed_initial_ua_staging_dir"',
        ):
            result = subprocess.run(
                ["bash", "-c", f'source "$1"; {body}', "test", str(R2_LAUNCHER)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("parallel VID R2 evidence collision", result.stderr)

    def test_r3_config_and_launcher_pin_r2_resume_source_with_runtime_root(self) -> None:
        r2 = json.loads(R2_CONFIG.read_text(encoding="utf-8"))
        r3 = json.loads(R3_CONFIG.read_text(encoding="utf-8"))
        for field in (
            "manifest", "image_root", "dataset", "split", "seed", "expected_manifest_sha256",
            "expected_row_count", "expected_video_count", "parallel_workers", "policies",
        ):
            self.assertEqual(r3[field], r2[field])
        self.assertEqual(r3["suite_id"], f"imagenet_vid_train_p35_training_calibration_{PARALLEL_R3_ID}")
        self.assertEqual(r3["output_dir"], f"outputs/{r3['suite_id']}")

        source = R3_LAUNCHER.read_text(encoding="utf-8")
        self.assertIn('parallel_id="parallel_r3_resume_20260717"', source)
        self.assertIn("parallel_r2_20260716_policy_suite.json", source)
        self.assertIn(".imagenet_vid_train_p35_training_calibration_parallel_r2_20260716.parallel-staging-5e3d26810deb411d992a8c3f6d1bf2d3", source)
        self.assertIn('resume_source_git_commit="662e62a38dbaa88c8f2b136f907ce291b493570f"', source)
        self.assertIn('resume_source_config_sha256="2b66d4b3a06881deb96becc2c0b6f8b66f0dd141efaac78b05d2cf7f29810d29"', source)
        self.assertIn('runtime_image_root="/home/kokomi/datasets/ILSVRC2015/Data/VID"', source)
        self.assertIn("accepted_resume_videos=1794", source)
        self.assertIn("accepted_resume_rows=502119", source)
        self.assertIn("--runtime-image-root", source)
        self.assertIn("--resume-source-staging-dir", source)
        self.assertIn("--resume-source-config", source)
        self.assertIn("--resume-source-git-commit", source)
        self.assertIn("--inspect-resume-plan", source)
        self.assertIn('--expected-resume-videos "$accepted_resume_videos"', source)
        self.assertIn('--expected-resume-rows "$accepted_resume_rows"', source)
        self.assertNotIn('"manifest", "image_root", "dataset"', source)
        self.assertNotIn('"expected_row_count", "expected_video_count", "parallel_workers"', source)
        self.assertNotIn("git remote", source)
        self.assertNotIn("git push", source)

    def test_r3_resume_plan_validation_passes_exact_accepted_totals_to_cli(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; uv() { printf "%s\\n" "$*"; }; validate_resume_plan',
                "test",
                str(R3_LAUNCHER),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--inspect-resume-plan", result.stdout)
        self.assertIn("--expected-resume-videos 1794", result.stdout)
        self.assertIn("--expected-resume-rows 502119", result.stdout)
        self.assertIn("--resume-source-staging-dir", result.stdout)

    def test_r3_external_and_foreground_preflight_fail_on_resume_plan_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            for context in ("external", "foreground"):
                with self.subTest(context=context):
                    result = subprocess.run(
                        [
                            "bash",
                            "-c",
                            """
source "$1"
log_path="$2/log"
screen_log_path="$2/screen.log"
resume_source_staging_dir="$2/source"
mkdir -p "$resume_source_staging_dir"
require_expected_launch_commit() { :; }
require_no_parallel_screen() { :; }
require_foreground_screen() { :; }
parallel_namespace_is_clear() { :; }
validate_config() { :; }
validate_resume_plan() { printf 'resume-plan-called\\n'; return 23; }
preflight "$3"
""",
                            "test",
                            str(R3_LAUNCHER),
                            temporary_directory,
                            context,
                        ],
                        cwd=REPO_ROOT,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(result.returncode, 23, result.stderr)
                    self.assertEqual(result.stdout, "resume-plan-called\n")
                    self.assertFalse((Path(temporary_directory) / "log").exists())
                    self.assertFalse((Path(temporary_directory) / "screen.log").exists())

    def test_r3_screen_command_requires_and_embeds_the_bound_commit(self) -> None:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        result = subprocess.run(
            [str(R3_LAUNCHER), "--print-screen-command", "--expected-launch-commit", commit],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn(f"p35_kcal_vid_{PARALLEL_R3_ID}", result.stdout)
        self.assertIn("screen -L -Logfile", result.stdout)
        self.assertIn(f"p35_training_calibration_imagenet_vid_{PARALLEL_R3_ID}.screen.log", result.stdout)
        self.assertIn("--run-foreground --expected-launch-commit", result.stdout)
        self.assertIn(commit, result.stdout)

    def test_r3_launcher_rejects_aliases_to_preserved_evidence(self) -> None:
        for body in (
            'log_path="$interrupted_parallel_r2_log_path"; require_distinct_from_preserved_evidence /tmp/new-output',
            'screen_log_path="$serial_retry_screen_log_path"; require_distinct_from_preserved_evidence /tmp/new-output',
            'require_distinct_from_preserved_evidence "$accepted_ua_retry_output"',
            'require_distinct_from_preserved_evidence "$resume_source_staging_dir"',
        ):
            result = subprocess.run(
                ["bash", "-c", f'source "$1"; {body}', "test", str(R3_LAUNCHER)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("parallel VID R3 resume evidence collision", result.stderr)


if __name__ == "__main__":
    unittest.main()
