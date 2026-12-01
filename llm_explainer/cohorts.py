"""Frozen user cohorts shared by all explanation models and sampling runs.

Like the leakage audit, sample each cohort from the remaining sorted eligible
pool. Generation demonstrations are synthetic, so audit-specific demonstration
exclusions do not apply here.
"""

import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import tempfile


DEFAULT_SPLIT_SEED = 42
DEFAULT_INFERENCE_SEED = 42
COHORT_SEEDS = (11, 22, 33, 44, 55)
logger = logging.getLogger(__name__)


class IncompatibleCohortBudgetError(ValueError):
    """Raised when an existing cohort manifest exceeds input budget for newly added models."""


def add_cohort_budget_arguments(parser, default=True):
    """Register CLI flags controlling reuse of existing manifests with oversized prompts for new models."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--allow_oversized_existing_cohorts",
        dest="allow_oversized_existing_cohorts",
        action="store_true",
        help=(
            "Reuse existing cohort manifests even if newly added models exceed the input token budget "
            "for some frozen users (default)."
        ),
    )
    group.add_argument(
        "--no_allow_oversized_existing_cohorts",
        dest="allow_oversized_existing_cohorts",
        action="store_false",
        help=(
            "Require existing cohort manifests to fit newly added models within the input token budget; "
            "archive an incompatible manifest and create new cohorts instead."
        ),
    )
    parser.set_defaults(allow_oversized_existing_cohorts=default)


def default_manifest_path(results_dir, domain_pair, num_users):
    """Use the same domain/user-count snapshot in standalone and pipeline runs."""
    return os.path.join(results_dir, "cohorts", domain_pair, f"users{num_users}.json")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def fingerprint_splits(source, history, test):
    return {name: digest({uid: sorted(items) for uid, items in split.items()})
            for name, split in (("source_all", source), ("target_history", history),
                                ("target_test", test))}


def cohort_settings(domain_pair, num_users, split_seed, min_rating, min_words,
                    prompt_version="v3", num_ctx=None):
    from llm_explainer.history_budget import budget_settings
    if num_users < 1:
        raise ValueError("num_users must be positive")
    return dict(domain_pair=domain_pair, num_users=num_users, split_seed=split_seed,
                min_rating=min_rating, min_review_words=min_words,
                cohort_seeds=list(COHORT_SEEDS),
                prompt_budget=budget_settings(prompt_version, num_ctx, domain_pair))


def sample_with_replacements(users, num_users, seed, check_user):
    """Keep the initial sample's eligible users; continue the same RNG for replacements."""
    rng = random.Random(seed)
    initial = rng.sample(users, num_users)
    attempted = {user["user_id"] for user in initial}
    remaining = [user for user in users if user["user_id"] not in attempted]
    selected, excluded, replacements, checks = [], [], [], []
    pending = initial
    while pending:
        for user in pending:
            result = check_user(user)
            checks.append(result)
            if result["eligible"]:
                selected.append(user)
            else:
                excluded.append(result)
                logger.info("Excluded user %s: prompt exceeds the token budget", user["user_id"])
        needed = num_users - len(selected)
        if not needed:
            break
        if len(remaining) < needed:
            raise ValueError(f"Not enough users fit the prompt budget for seed {seed}: "
                             f"accepted {len(selected)} of {num_users}, excluded {len(excluded)}. "
                             "Reduce --num_users or increase --num_ctx.")
        pending = rng.sample(remaining, needed)
        ids = {user["user_id"] for user in pending}
        remaining = [user for user in remaining if user["user_id"] not in ids]
        replacements.extend(user["user_id"] for user in pending)
    audit = dict(initial_user_ids=[user["user_id"] for user in initial],
                 replacement_user_ids=replacements, excluded_users=excluded, checks=checks,
                 final_user_ids=sorted(user["user_id"] for user in selected))
    selected.sort(key=lambda user: user["user_id"])
    return selected, audit


def make_manifest(users, settings, split_fingerprints, budget=None):
    remaining = sorted(users, key=lambda user: user["user_id"])
    if len({user["user_id"] for user in remaining}) != len(remaining):
        raise ValueError("Eligible pool contains duplicate user IDs")
    required = len(COHORT_SEEDS) * settings["num_users"]
    if len(remaining) < required:
        raise ValueError(f"Need {required} eligible users for five disjoint cohorts; "
                         f"only {len(remaining)} available. Reduce --num_users.")
    if budget is None:
        from llm_explainer.history_budget import HistoryBudget
        budget = HistoryBudget(settings["prompt_budget"])
    cohorts, rejected = [], set()
    for seed in COHORT_SEEDS:
        if len(remaining) < settings["num_users"]:
            raise ValueError(f"Not enough users fit the prompt budget for seed {seed}; reduce --num_users.")
        selected, audit = sample_with_replacements(remaining, settings["num_users"], seed, budget.check_user)
        rejected.update(result["user_id"] for result in audit["excluded_users"])
        chosen = {user["user_id"] for user in selected}
        remaining = [user for user in remaining if user["user_id"] not in chosen | rejected]
        cohorts.append(dict(seed=seed, users=selected, selection_audit=audit))
        logger.info("Cohort seed %s: kept %s users, excluded %s oversized users", seed,
                    len(selected), len(audit["excluded_users"]))
    manifest = dict(schema_version=2, settings=settings, tokenizer_metadata=budget.metadata,
                    eligible_pool_size=len(users), split_fingerprints=split_fingerprints, cohorts=cohorts)
    manifest["sha256"] = digest(manifest)
    return manifest


def _extra_tokenizers_if_compatible(old_settings, new_settings):
    """Return newly added tokenizer configs when all other settings and prior tokenizers match."""
    if not isinstance(old_settings, dict) or not isinstance(new_settings, dict):
        return None
    if old_settings.keys() != new_settings.keys():
        return None
    for key in old_settings:
        if key != "prompt_budget" and old_settings[key] != new_settings[key]:
            return None
    old_budget = old_settings.get("prompt_budget")
    new_budget = new_settings.get("prompt_budget")
    if not isinstance(old_budget, dict) or not isinstance(new_budget, dict):
        return None
    if old_budget.keys() != new_budget.keys():
        return None
    for key in old_budget:
        if key != "tokenizers" and old_budget[key] != new_budget[key]:
            return None
    old_toks = old_budget.get("tokenizers")
    new_toks = new_budget.get("tokenizers")
    if not isinstance(old_toks, dict) or not isinstance(new_toks, dict):
        return None
    for model, spec in old_toks.items():
        if model not in new_toks or new_toks[model] != spec:
            return None
    extra = {model: spec for model, spec in new_toks.items() if model not in old_toks}
    return extra or None


def validate_manifest(manifest, settings, allow_oversized_existing=True):
    if manifest.get("schema_version") != 2:
        raise ValueError("Cohort manifest settings differ or it predates token-budget filtering. "
                         "Archive the old manifest or use a new --cohort_manifest path.")
    if manifest.get("sha256") != digest({k: v for k, v in manifest.items() if k != "sha256"}):
        raise ValueError("Cohort manifest checksum mismatch")
    cohorts = manifest["cohorts"]
    if [cohort["seed"] for cohort in cohorts] != list(COHORT_SEEDS):
        raise ValueError("Cohort manifest must contain all five ordered sampling seeds")
    seen = set()
    for cohort in cohorts:
        ids = [user["user_id"] for user in cohort["users"]]
        if len(ids) != settings["num_users"] or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Cohorts must have the requested size and disjoint user IDs")
        seen.update(ids)
        audit = cohort["selection_audit"]
        accepted = [result["user_id"] for result in audit["checks"] if result["eligible"]]
        if sorted(accepted) != sorted(ids) or audit["final_user_ids"] != sorted(ids):
            raise ValueError("Cohort selection audit differs from the frozen users")

    if manifest.get("settings") != settings:
        extra_tokenizers = _extra_tokenizers_if_compatible(manifest.get("settings"), settings)
        if not extra_tokenizers:
            raise ValueError("Cohort manifest settings differ or it predates token-budget filtering. "
                             "Archive the old manifest or use a new --cohort_manifest path.")
        if allow_oversized_existing:
            logger.warning(
                "Existing cohort manifest was built with a subset of current models (newly added: %s); "
                "reusing frozen cohorts without enforcing input budget for newly added models "
                "(--allow_oversized_existing_cohorts).",
                ", ".join(extra_tokenizers),
            )
            return
        from llm_explainer.history_budget import HistoryBudget
        extra_budget = HistoryBudget({**settings["prompt_budget"], "tokenizers": extra_tokenizers})
        incompatible = []
        for cohort in cohorts:
            for user in cohort["users"]:
                result = extra_budget.check_user(user)
                if not result["eligible"]:
                    over_models = [
                        f"{m} ({info['input_tokens']}>{settings['prompt_budget']['input_budget']})"
                        for m, info in result["max_input_tokens_by_model"].items()
                        if info["input_tokens"] > settings["prompt_budget"]["input_budget"]
                    ]
                    incompatible.append(f"seed{cohort['seed']}:{user['user_id']}[{', '.join(over_models)}]")
                    if len(incompatible) > 5:
                        break
            if len(incompatible) > 5:
                break
        if incompatible:
            raise IncompatibleCohortBudgetError(
                "Existing cohort manifest contains users exceeding the input budget for newly added models: "
                + "; ".join(incompatible[:5])
                + ("..." if len(incompatible) > 5 else "")
                + ". Archive the old manifest or use a new --cohort_manifest path."
            )
        logger.info(
            "Existing cohort manifest is compatible with newly added models (%s); reusing frozen cohorts.",
            ", ".join(extra_tokenizers),
        )


def _archive_manifest(path):
    """Move an existing manifest to an archive subfolder without overwriting previous backups."""
    archive_dir = path.parent / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = archive_dir / f"{path.stem}_{stamp}{path.suffix}"
    index = 2
    while candidate.exists():
        candidate = archive_dir / f"{path.stem}_{stamp}_{index}{path.suffix}"
        index += 1
    os.replace(path, candidate)
    return candidate


def load_or_prepare_manifest(path, settings, extractor_factory=None, allow_oversized_existing=True):
    """Extract all eligible profiles once; later models read the frozen snapshot."""
    path = Path(path)
    incompatible_reason = None
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        try:
            validate_manifest(manifest, settings, allow_oversized_existing=allow_oversized_existing)
            return manifest
        except IncompatibleCohortBudgetError as exc:
            if allow_oversized_existing:
                raise
            incompatible_reason = str(exc)
    if extractor_factory is None:
        from llm_explainer.data_extractor import DataExtractor
        extractor_factory = DataExtractor
    extractor = extractor_factory(domain_pair=settings["domain_pair"],
                                  split_seed=settings["split_seed"],
                                  sampling_seed=DEFAULT_SPLIT_SEED,
                                  min_rating=settings["min_rating"],
                                  min_held_out_words=settings["min_review_words"])
    # Bypass the finite candidate-pool optimisation, as the leakage audit does.
    users = extractor.get_users_for_validation(num_users=sys.maxsize)
    manifest = make_manifest(users, settings, extractor.split_fingerprints)
    path.parent.mkdir(parents=True, exist_ok=True)
    if incompatible_reason and path.exists():
        archived = _archive_manifest(path)
        logger.warning(
            "%s Archived previous manifest to %s and saving new cohorts to %s.",
            incompatible_reason,
            archived,
            path,
        )
    # Readers must never observe a partially written snapshot.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return manifest


def select_cohort(manifest, sampling_seed):
    for cohort in manifest["cohorts"]:
        if cohort["seed"] == sampling_seed:
            return cohort["users"]
    raise ValueError(f"Sampling seed must be one of {list(COHORT_SEEDS)}")
