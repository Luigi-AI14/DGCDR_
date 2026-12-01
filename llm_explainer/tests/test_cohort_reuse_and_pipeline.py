"""Offline unit tests for cohort manifest reuse, archiving/recreation, and pipeline CLI flags."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_explainer.cohorts import (
    COHORT_SEEDS,
    IncompatibleCohortBudgetError,
    cohort_settings,
    load_or_prepare_manifest,
    make_manifest,
    validate_manifest,
)
from llm_explainer.config import GENERATOR_MODELS
import run_llm_explainer_pipeline as pipeline
import run_llm_explanations as validator


def _fake_users(count=15):
    users = []
    for idx in range(count):
        users.append({
            "user_id": f"U_{idx:03d}",
            "source_domain": "Clothing, Shoes & Jewelry (Cloth)",
            "target_domain": "Electronics (Elec)",
            "source_history": [{"item_id": f"S_{idx}", "item_title": "Jacket", "review_title": "Good", "review_text": "Warm jacket fits well."}],
            "target_history": [{"item_id": f"T_{idx}", "item_title": "Headphones", "review_title": "Nice", "review_text": "Clear sound quality."}],
            "held_out_items": [{
                "item_id": f"H_{idx}",
                "item_title": "USB Cable",
                "ground_truth_title": "Solid cable",
                "ground_truth_review": "Works reliably every day without issues.",
                "ground_truth_rating": 5.0,
            }],
        })
    return users


class _FakeBudget:
    """Deterministic budget stub keyed by user_id and configured tokenizers."""

    def __init__(self, settings, oversized_users_by_model=None):
        self.settings = settings
        self.tokenizers = settings["tokenizers"]
        self.oversized = oversized_users_by_model or {}
        self.metadata = {
            model: {**spec, "resolved_revision": spec["revision"], "sha256": f"sha_{model}"}
            for model, spec in self.tokenizers.items()
        }

    def check_user(self, user):
        uid = user["user_id"]
        maxima = {}
        fits = True
        for model in self.tokenizers:
            limit = self.settings["input_budget"]
            tokens = limit + 50 if uid in self.oversized.get(model, set()) else 100
            if tokens > limit:
                fits = False
            maxima[model] = {
                "input_tokens": tokens,
                "item_id": user["held_out_items"][0]["item_id"],
                "generation_mode": "few-shot",
            }
        return {
            "user_id": uid,
            "eligible": fits,
            "max_input_tokens_by_model": maxima,
            "reason": None if fits else "prompt_exceeds_input_budget",
        }


class _FakeExtractor:
    def __init__(self, users, **kwargs):
        self._users = users
        self.split_fingerprints = {"source_all": "a", "target_history": "b", "target_test": "c"}

    def get_users_for_validation(self, num_users=None):
        return copy.deepcopy(self._users)


class CohortReuseTests(unittest.TestCase):
    def _three_model_settings(self):
        full = cohort_settings("Cloth-Elec", num_users=2, split_seed=42, min_rating=4.0, min_words=5)
        old = copy.deepcopy(full)
        old["prompt_budget"]["tokenizers"] = {
            m: full["prompt_budget"]["tokenizers"][m]
            for m in GENERATOR_MODELS[:3]
        }
        return old, full

    def test_reuse_existing_three_model_manifest_by_default_even_with_oversized_new_models(self):
        old_settings, new_settings = self._three_model_settings()
        users = _fake_users(15)
        old_budget = _FakeBudget(old_settings["prompt_budget"])
        old_manifest = make_manifest(users, old_settings, {"source_all": "a", "target_history": "b", "target_test": "c"}, budget=old_budget)

        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "cohorts" / "Cloth-Elec" / "users2.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(old_manifest), encoding="utf-8")

            # Should NOT instantiate HistoryBudget or fail when allow_oversized_existing=True (default).
            with patch("llm_explainer.history_budget.HistoryBudget", side_effect=AssertionError("Should not run budget check")):
                loaded = load_or_prepare_manifest(manifest_path, new_settings)

            self.assertEqual(loaded["sha256"], old_manifest["sha256"])
            self.assertFalse((manifest_path.parent / "archive").exists())

    def test_disabling_flag_reuses_compatible_manifest_without_archiving(self):
        old_settings, new_settings = self._three_model_settings()
        users = _fake_users(15)
        old_budget = _FakeBudget(old_settings["prompt_budget"])
        old_manifest = make_manifest(users, old_settings, {"source_all": "a", "target_history": "b", "target_test": "c"}, budget=old_budget)

        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "cohorts" / "Cloth-Elec" / "users2.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(old_manifest), encoding="utf-8")

            with patch("llm_explainer.history_budget.HistoryBudget", side_effect=lambda cfg: _FakeBudget(cfg)):
                loaded = load_or_prepare_manifest(manifest_path, new_settings, allow_oversized_existing=False)

            self.assertEqual(loaded["sha256"], old_manifest["sha256"])
            self.assertFalse((manifest_path.parent / "archive").exists())

    def test_disabling_flag_archives_oversized_manifest_and_creates_new_cohorts(self):
        old_settings, new_settings = self._three_model_settings()
        users = _fake_users(15)
        old_budget = _FakeBudget(old_settings["prompt_budget"])
        old_manifest = make_manifest(users, old_settings, {"source_all": "a", "target_history": "b", "target_test": "c"}, budget=old_budget)

        # Make one frozen user in seed 11 exceed budget for mistral-nemo:12b.
        oversized_uid = old_manifest["cohorts"][0]["users"][0]["user_id"]
        oversized_map = {"mistral-nemo:12b": {oversized_uid}}

        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "cohorts" / "Cloth-Elec" / "users2.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(old_manifest), encoding="utf-8")

            with patch("llm_explainer.history_budget.HistoryBudget", side_effect=lambda cfg: _FakeBudget(cfg, oversized_map)):
                new_manifest = load_or_prepare_manifest(
                    manifest_path,
                    new_settings,
                    extractor_factory=lambda **kw: _FakeExtractor(users, **kw),
                    allow_oversized_existing=False,
                )

            self.assertEqual(new_manifest["settings"], new_settings)
            self.assertNotEqual(new_manifest["sha256"], old_manifest["sha256"])
            all_new_uids = {u["user_id"] for c in new_manifest["cohorts"] for u in c["users"]}
            self.assertNotIn(oversized_uid, all_new_uids)
            self.assertEqual(len(all_new_uids), len(COHORT_SEEDS) * 2)

            archived_files = list((manifest_path.parent / "archive").glob("users2_*.json"))
            self.assertEqual(len(archived_files), 1)
            archived_data = json.loads(archived_files[0].read_text(encoding="utf-8"))
            self.assertEqual(archived_data["sha256"], old_manifest["sha256"])

            # Subsequent pipeline models reuse the newly generated manifest.
            reloaded = load_or_prepare_manifest(manifest_path, new_settings, allow_oversized_existing=False)
            self.assertEqual(reloaded["sha256"], new_manifest["sha256"])

    def test_validate_manifest_still_rejects_non_tokenizer_mismatches(self):
        old_settings, new_settings = self._three_model_settings()
        users = _fake_users(15)
        old_budget = _FakeBudget(old_settings["prompt_budget"])
        old_manifest = make_manifest(users, old_settings, {"source_all": "a", "target_history": "b", "target_test": "c"}, budget=old_budget)

        bad_settings = copy.deepcopy(new_settings)
        bad_settings["prompt_budget"]["num_ctx"] = 16384
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(old_manifest, bad_settings, allow_oversized_existing=True)
        self.assertNotIsInstance(ctx.exception, IncompatibleCohortBudgetError)


class PipelineCLITests(unittest.TestCase):
    def test_pipeline_default_and_disabled_flag_forwarded(self):
        with patch.object(sys, "argv", ["run_llm_explainer_pipeline.py", "--models", "qwen3.8", "mistral", "muse"]):
            args = pipeline.parse_args()
        self.assertTrue(args.allow_oversized_existing_cohorts)
        self.assertEqual(args.models, ["qwen3.8:27b", "mistral-nemo:12b", "muse-glimmer:30b"])

        with patch.object(sys, "argv", [
            "run_llm_explainer_pipeline.py",
            "--models", "qwen3.8", "mistral", "muse",
            "--no_allow_oversized_existing_cohorts",
            "--skip_judge",
        ]):
            disabled_args = pipeline.parse_args()
        self.assertFalse(disabled_args.allow_oversized_existing_cohorts)

        recorded_cmds = []

        def fake_run_command(cmd, cwd=pipeline.REPO_ROOT):
            recorded_cmds.append(cmd)
            return 3, []  # Model missing -> skip cleanly

        with patch("run_llm_explainer_pipeline.run_command_streaming", side_effect=fake_run_command):
            pipeline.run_seed(disabled_args)

        self.assertEqual(len(recorded_cmds), 3)
        for cmd in recorded_cmds:
            self.assertIn("--no_allow_oversized_existing_cohorts", cmd)
            self.assertIn("--cohort_manifest", cmd)

    def test_standalone_validator_flag_defaults_and_disable(self):
        with patch.object(sys, "argv", ["run_llm_explanations.py", "--model", "qwen3.8:27b"]):
            args = validator.parse_args()
        self.assertTrue(args.allow_oversized_existing_cohorts)

        with patch.object(sys, "argv", ["run_llm_explanations.py", "--model", "qwen3.8:27b", "--no_allow_oversized_existing_cohorts"]):
            args_disabled = validator.parse_args()
        self.assertFalse(args_disabled.allow_oversized_existing_cohorts)


if __name__ == "__main__":
    unittest.main()
