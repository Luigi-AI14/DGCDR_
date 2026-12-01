"""
Main execution script for LLM explanation generation and validation on DGCDR recommendations.

Pipeline steps:
1. Filter dataset keeping rating >= 4.0 and non-empty reviews (check_review_null.py criteria).
2. Extract user history (100% source, 80% target) enriched with item titles, review titles and texts.
3. Extract target held-out items (remaining 20% target test set).
4. Compose a personalized English prompt per user/item using v3 (or legacy v2), and optionally save it.
5. Generate explanations using the selected Ollama LLM.
6. Compute syntactic metrics (BLEU, ROUGE-1, ROUGE-2, ROUGE-L) comparing explanation vs actual user review.
7. Compute user-level and global average metrics.
8. Export structured JSON result file.
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import sys

from llm_explainer.config import DEFAULT_SETTINGS, DOMAIN_CONFIGS, GENERATOR_MODELS
from llm_explainer.result_paths import explanation_directory
from llm_explainer.cohorts import (
    COHORT_SEEDS, DEFAULT_SPLIT_SEED, DEFAULT_INFERENCE_SEED, cohort_settings,
    load_or_prepare_manifest, select_cohort,
    default_manifest_path,
    sample_with_replacements,
    add_cohort_budget_arguments,
)
from llm_explainer.history_budget import HistoryBudget, budget_settings
from llm_explainer.explanation_cache import ExplanationCache
from llm_explainer.markdown_exporter import (
    generate_markdown_report, readable_model_name, available_report_basename,
)
from llm_explainer.metrics import (
    ReferenceEmbeddingCache,
    batch_compute_bert_score,
    batch_compute_candidate_embeddings,
    batch_compute_cosine_similarities,
    compute_syntactic_metrics,
    format_reference_with_title,
    get_sbert_model,
    validate_and_resolve_sbert_model,
)
from llm_explainer.ollama_client import OllamaClient
from llm_explainer.prompt_builder import (
    DEFAULT_PROMPT_VERSION, GENERATION_PROMPT_VERSIONS, build_item_prompt,
    generation_prompt_metadata, add_generation_mode_arguments,
    normalize_generation_arguments, generation_run_version,
    add_prompt_saving_arguments,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("DGCDR_LLM_Validator")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate and validate LLM explanations for DGCDR recommendations."
    )
    parser.add_argument(
        "--num_users",
        "-n",
        type=int,
        default=DEFAULT_SETTINGS["num_users"],
        help=f"Number of users to validate (default: {DEFAULT_SETTINGS['num_users']}).",
    )
    parser.add_argument(
        "--domain_pair",
        "-d",
        type=str,
        default=DEFAULT_SETTINGS["domain_pair"],
        choices=list(DOMAIN_CONFIGS.keys()),
        help="Domain pair (default: Cloth-Elec).",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=DEFAULT_SETTINGS["seed"],
        help=f"User sampling seed, independent of the RecBole split (default: {DEFAULT_SETTINGS['seed']}).",
    )
    parser.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED,
                        help="RecBole split seed (default: 42).")
    parser.add_argument("--inference_seed", type=int, default=DEFAULT_INFERENCE_SEED,
                        help="Generation inference seed (default: 42).")
    cohorts = parser.add_mutually_exclusive_group()
    cohorts.add_argument("--cohort_manifest", default=None,
                         help="Custom frozen-cohort JSON; default: <output_dir>/cohorts/<domain_pair>/users<num_users>.json.")
    cohorts.add_argument("--independent_sampling", action="store_true",
                         help="Opt out of frozen cohorts and sample users independently; permits any sampling seed.")
    add_cohort_budget_arguments(parser, DEFAULT_SETTINGS["allow_oversized_existing_cohorts"])
    parser.add_argument(
        "--rating_threshold",
        "-r",
        type=float,
        default=DEFAULT_SETTINGS["rating_threshold"],
        help="Minimum rating threshold to include interactions (default: 4.0).",
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=DEFAULT_SETTINGS["temperature"],
        help="LLM sampling temperature (default: 0.0 for deterministic reproducibility).",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=DEFAULT_SETTINGS["model_name"],
        help="Ollama model name (default: qwen3.5:9b).",
    )
    parser.add_argument(
        "--prompt_version",
        "-pv",
        type=str,
        default=DEFAULT_SETTINGS.get("prompt_version", DEFAULT_PROMPT_VERSION),
        choices=GENERATION_PROMPT_VERSIONS,
        help="Generation template: v3 (default) or legacy v2; examples selected by --generation_mode.",
    )
    add_generation_mode_arguments(parser, DEFAULT_SETTINGS.get("no_few_shot", False))
    parser.add_argument(
        "--ollama_url",
        type=str,
        default=DEFAULT_SETTINGS["ollama_url"],
        help="Ollama server endpoint URL (default: http://localhost:11434).",
    )
    parser.add_argument(
        "--prompts_dir",
        type=str,
        default=DEFAULT_SETTINGS["prompts_dir"],
        help="Prompt output root when saving is enabled (default: saved_prompts).",
    )
    add_prompt_saving_arguments(parser, DEFAULT_SETTINGS["save_prompts"])
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_SETTINGS["output_dir"],
        help="Root for validation reports (default: results_explanations; grouped by domain, seed and generator).",
    )
    parser.add_argument(
        "--sbert_model",
        type=str,
        default=DEFAULT_SETTINGS.get("sbert_model", "BAAI/bge-large-en-v1.5"),
        help=f"Sentence-BERT model for semantic similarity (default: {DEFAULT_SETTINGS['sbert_model']}).",
    )
    parser.add_argument(
        "--min_review_words",
        type=int,
        default=DEFAULT_SETTINGS.get("min_review_words", 5),
        help="Minimum words threshold to filter ultra-short reviews in quintiles (default: 5).",
    )
    parser.add_argument(
        "--use_title_in_quintiles",
        action="store_true",
        default=DEFAULT_SETTINGS.get("use_title_in_quintiles", True),
        help="Whether to include review title in quintile word count classification (default: True).",
    )
    parser.add_argument(
        "--no_title_in_quintiles",
        action="store_false",
        dest="use_title_in_quintiles",
        help="Exclude review title from quintile word count classification.",
    )
    parser.add_argument(
        "--num_ctx",
        type=int,
        default=DEFAULT_SETTINGS.get("num_ctx", 32768),
        help="Ollama context window size num_ctx (default: 32768).",
    )
    parser.add_argument(
        "--sbert_batch_size",
        type=int,
        default=16,
        help="Batch size for Sentence-BERT embedding encoding (default: 16 to safely fit in GPU VRAM).",
    )
    parser.add_argument(
        "--sbert_max_seq_length",
        type=int,
        default=512,
        help="Maximum sequence length tokens for Sentence-BERT model (default: 512, prevents quadratic VRAM explosion on 8k models).",
    )
    for kind, label in (("sbert", "reference embedding"), ("llm", "explanation")):
        cache = parser.add_mutually_exclusive_group()
        cache.add_argument(f"--no_cache_{kind}", dest=f"no_cache_{kind}", action="store_true",
                           help=f"Disable the {label} cache (default).")
        cache.add_argument(f"--cache_{kind}", dest=f"no_cache_{kind}", action="store_false",
                           help=f"Enable the {label} cache.")
        parser.set_defaults(**{f"no_cache_{kind}": DEFAULT_SETTINGS[f"no_cache_{kind}"]})
    parser.add_argument(
        "--bertscore_model",
        type=str,
        default=DEFAULT_SETTINGS.get("bertscore_model", "roberta-large"),
        help="Hugging Face model identifier for BERTScore (default: roberta-large).",
    )
    parser.add_argument(
        "--bertscore_batch_size",
        type=int,
        default=DEFAULT_SETTINGS.get("bertscore_batch_size", 16),
        help="Batch size for BERTScore token encoding (default: 16).",
    )
    parser.add_argument(
        "--no_bertscore",
        action="store_true",
        help="Disable computation of BERTScore metrics.",
    )
    parser.add_argument(
        "--bertscore_rescale_baseline",
        action="store_true",
        default=DEFAULT_SETTINGS.get("bertscore_rescale_with_baseline", True),
        help="Rescale BERTScore using empirical baselines (default: True).",
    )
    parser.add_argument(
        "--no_bertscore_rescale_baseline",
        action="store_false",
        dest="bertscore_rescale_baseline",
        help="Disable baseline rescaling for BERTScore (use raw scores).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Perform data extraction and prompt generation with mock LLM explanations (dry run).",
    )
    args = normalize_generation_arguments(parser.parse_args())
    if args.num_users < 1:
        parser.error("--num_users must be positive")
    try:
        budget_settings(args.prompt_version, args.num_ctx, args.domain_pair)
    except ValueError as exc:
        parser.error(str(exc))
    if args.model not in GENERATOR_MODELS:
        parser.error("History-budget checks need a tokenizer for this model; add it to "
                     "GENERATOR_MODELS and history_budget.TOKENIZERS first.")
    if not args.independent_sampling and args.cohort_manifest is None:
        args.cohort_manifest = default_manifest_path(args.output_dir, args.domain_pair, args.num_users)
    if args.cohort_manifest and args.seed not in COHORT_SEEDS:
        parser.error(f"Frozen cohorts require --seed to be one of {list(COHORT_SEEDS)}; "
                     "use --independent_sampling for other seeds")
    return args



def main():
    args = parse_args()
    prompt_metadata = generation_prompt_metadata(args.prompt_version, args.generation_mode, args.domain_pair)
    # Keep CLI help/template selection usable without loading the ML stack.
    from recbole.utils import init_seed
    from llm_explainer.data_extractor import DataExtractor
    from llm_explainer.quintiles import QuintileManager

    init_seed(args.inference_seed, reproducibility=True)

    # 0. Early Validation: Check that the Sentence-BERT model exists and resolves BEFORE running any heavy tasks or Ollama
    try:
        resolved_sbert = validate_and_resolve_sbert_model(args.sbert_model)
        if resolved_sbert != args.sbert_model:
            logger.info(f"Resolved shorthand SBERT model '{args.sbert_model}' -> '{resolved_sbert}'")
            args.sbert_model = resolved_sbert
        logger.info(f"Sentence-BERT model identifier verified: '{args.sbert_model}'")
    except ValueError as e:
        print("\n" + "!" * 90)
        print(" [FATAL ERROR] Invalid Sentence-BERT model identifier")
        print("!" * 90)
        print(f"{e}\n")
        print("Aborting execution immediately to prevent wasted computation.")
        print("!" * 90 + "\n")
        sys.exit(1)

    print("=" * 80)
    print(" DGCDR EXPLANATION & VALIDATION PIPELINE ")
    print("=" * 80)
    print(f"Domain Pair:         {args.domain_pair}")
    print(f"Number of Users:     {args.num_users}")
    print(f"RecBole Split Seed:  {args.split_seed}")
    print(f"Sampling Seed:       {args.seed}")
    print(f"Inference Seed:      {args.inference_seed}")
    print(f"Temperature:         {args.temperature}")
    print(f"Rating Threshold:    >= {args.rating_threshold}")
    print(f"Held-out Min Words:  >= {args.min_review_words} words (including title)")
    print(f"Sampling Strategy:   Uniform random distribution (seed={args.seed})")
    print(f"Prompt Version:      {args.prompt_version}")
    print(f"Generation Mode:     {args.generation_mode}")
    print(f"Generation Template: {prompt_metadata['template_file'] or 'legacy v2 builder'}")
    print(f"Template SHA-256:    {prompt_metadata['template_sha256'] or 'N/A'}")
    print(f"Few-Shot Examples:   {'Disabled (--no_few_shot)' if args.no_few_shot else 'Enabled'}")
    print(f"LLM Model:           {args.model} ({'DRY RUN / MOCK' if args.dry_run else 'Ollama Local API'})")
    print(f"Sentence-BERT Model: {args.sbert_model}")
    print(f"SBERT Batch Size:    {args.sbert_batch_size}")
    print(f"SBERT Max Seq Len:   {args.sbert_max_seq_length} tokens")
    print(f"SBERT Cache Enabled: {not args.no_cache_sbert}")
    print(f"BERTScore Model:     {args.bertscore_model if not args.no_bertscore else 'Disabled'}")
    print(f"BERTScore Batch Size:{args.bertscore_batch_size}")
    print(f"BERTScore Rescaled:  {args.bertscore_rescale_baseline if not args.no_bertscore else 'N/A'}")
    print(f"LLM Cache Enabled:   {not args.no_cache_llm}")
    print(f"Context Window:      {args.num_ctx} tokens")
    print(f"Quintile Min Words:  >= {args.min_review_words} words (excluding < {args.min_review_words})")
    print(f"Use Title in Q-Word: {args.use_title_in_quintiles}")
    print(f"Save Prompts:        {args.save_prompts}")
    print(f"Prompts Directory:   {args.prompts_dir if args.save_prompts else 'Disabled'}")
    print(f"Output Directory:    {args.output_dir}")
    print(f"Oversized Cohorts:   {'Allow existing' if args.allow_oversized_existing_cohorts else 'Recreate if exceeded'}")
    print("=" * 80)

    if args.save_prompts:
        os.makedirs(args.prompts_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Initialize Ollama client
    ollama_client = OllamaClient(
        base_url=args.ollama_url,
        model=args.model,
        temperature=args.temperature,
        seed=args.inference_seed,
        num_ctx=args.num_ctx,
        think=False,
    )
    if not args.dry_run:
        logger.info(f"Checking Ollama server connectivity and model '{args.model}' at {args.ollama_url}...")
        available = ollama_client.is_model_available(args.model)
        if available is None:
            logger.error(
                f"Could not connect to Ollama at {args.ollama_url}. "
                "Ensure Ollama is running ('ollama serve')."
            )
            sys.exit(2)
        if not available:
            logger.error(
                f"Model '{args.model}' is not installed locally in Ollama at {args.ollama_url}. "
                f"Pull it first with: ollama pull {args.model}"
            )
            sys.exit(3)

    # 2. Initialize Quintile stratification manager (Scenario A)
    logger.info(f"Initializing QuintileManager for {args.domain_pair} (min_words={args.min_review_words})...")
    qm = QuintileManager(
        domain_pair=args.domain_pair,
        min_words=args.min_review_words,
        min_rating=args.rating_threshold,
        use_title=args.use_title_in_quintiles,
    )

    # 2.5 Initialize LLM Explanation cache
    cache_prompt_ver = generation_run_version(args.prompt_version, args.generation_mode)
    expl_cache = None
    if not args.no_cache_llm:
        expl_cache = ExplanationCache(
            domain_pair=args.domain_pair,
            model_name=args.model,
            prompt_version=cache_prompt_ver,
            prompt_hash=prompt_metadata["cache_sha256"],
            results_dir=args.output_dir,
            sampling_seed=args.seed,
            split_seed=args.split_seed,
            inference_seed=args.inference_seed,
        )
        logger.info(
            f"LLM Explanation Cache active ({expl_cache.cache_file}): {expl_cache.total_explanations} explanations "
            f"for {expl_cache.total_users} users available on disk."
        )
    else:
        logger.info("LLM Explanation Cache disabled via --no_cache_llm flag.")

    # 3. Sentence-BERT model will be loaded after LLM generation to maximize GPU VRAM
    logger.info(
        f"Sentence-BERT model ({args.sbert_model}) will be loaded at the end of the pipeline "
        f"for batched GPU encoding (batch_size={args.sbert_batch_size}, cache={not args.no_cache_sbert})."
    )

    # 4. Extract Data & Splits
    manifest = None
    selection_audit = None
    token_budget = budget_settings(args.prompt_version, args.num_ctx, args.domain_pair)
    tokenizer_metadata = None
    if args.cohort_manifest:
        settings = cohort_settings(args.domain_pair, args.num_users, args.split_seed,
                                   args.rating_threshold, args.min_review_words,
                                   args.prompt_version, args.num_ctx)
        manifest = load_or_prepare_manifest(
            args.cohort_manifest,
            settings,
            allow_oversized_existing=args.allow_oversized_existing_cohorts,
        )
        users_data = select_cohort(manifest, args.seed)
        selection_audit = next(c["selection_audit"] for c in manifest["cohorts"] if c["seed"] == args.seed)
        tokenizer_metadata = manifest["tokenizer_metadata"]
        split_fingerprints = manifest["split_fingerprints"]
        logger.info("Frozen cohort: %s (SHA-256 %s)", args.cohort_manifest, manifest["sha256"])
    else:
        extractor = DataExtractor(
            domain_pair=args.domain_pair,
            split_seed=args.split_seed,
            sampling_seed=args.seed,
            min_rating=args.rating_threshold,
            min_held_out_words=args.min_review_words,
        )
        pool = extractor.get_users_for_validation(num_users=sys.maxsize)
        if len(pool) < args.num_users:
            raise ValueError(f"Need {args.num_users} eligible users; only {len(pool)} available.")
        budget = HistoryBudget(token_budget)
        users_data, selection_audit = sample_with_replacements(
            sorted(pool, key=lambda user: user["user_id"]), args.num_users, args.seed, budget.check_user)
        tokenizer_metadata = budget.metadata
        split_fingerprints = extractor.split_fingerprints
    if not users_data:
        logger.error("No eligible users found matching all constraints!")
        sys.exit(1)

    # Preparing a new manifest initializes/consumes RecBole RNGs; loading an
    # existing one does not. Start inference from the same state in both cases.
    init_seed(args.inference_seed, reproducibility=True)

    # Prepare output filenames and dedicated run prompt directory
    # Format: "dominio source"-"dominio target"_"Nome LLM"[_version]_"data e ora"
    run_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_basename = (f"explanations_{readable_model_name(args.model)}"
                       f"_{args.prompt_version}-{args.generation_mode}_seed-{args.seed}_{run_timestamp}")
    domain_model_output_dir = explanation_directory(args.output_dir, args.domain_pair, args.seed,
        args.model, args.prompt_version, args.generation_mode)
    os.makedirs(domain_model_output_dir, exist_ok=True)
    output_basename = available_report_basename(output_basename, domain_model_output_dir,
                                                args.prompts_dir if args.save_prompts else None)
    output_filename = f"{output_basename}.json"
    md_filename = f"{output_basename}.md"
    output_filepath = os.path.join(domain_model_output_dir, output_filename)
    md_filepath = os.path.join(domain_model_output_dir, md_filename)

    run_prompts_dir = None
    if args.save_prompts:
        run_prompts_dir = os.path.join(args.prompts_dir, f"prompt_{output_basename}")
        os.makedirs(run_prompts_dir, exist_ok=True)
        logger.info(f"Prompts for this run will be saved in: {run_prompts_dir}")
    if run_prompts_dir and prompt_metadata["template_file"]:
        # Archive the exact template as well as the per-item rendered user prompts.
        with open(prompt_metadata["template_file"], "r", encoding="utf-8") as source:
            template_text = source.read()
        with open(os.path.join(run_prompts_dir, "generation_template.txt"), "w", encoding="utf-8") as snapshot:
            snapshot.write(template_text)

    all_user_results = []
    global_bleu_scores = []
    global_r1_scores = []
    global_r2_scores = []
    global_rl_scores = []
    global_sbert_scores = []
    all_evaluated_items = []
    eval_items_queue = []

    # 5. Process each user (LLM Generation + Fast Syntactic Metrics)
    for u_idx, user in enumerate(users_data, 1):
        uid = user["user_id"]
        logger.info(f"\n[{u_idx}/{len(users_data)}] Processing User: {uid}")
        logger.info(
            f"  History items: {len(user['source_history'])} source ({args.domain_pair.split('-')[0]}), "
            f"{len(user['target_history'])} target ({args.domain_pair.split('-')[1]})"
        )
        logger.info(f"  Held-out items to explain: {len(user['held_out_items'])}")

        total_user_items = len(user["held_out_items"])

        # Obtain explanations: check cache first (user-level 'all or nothing'), otherwise invoke LLM item-by-item
        expected_ids = [it["item_id"] for it in user["held_out_items"]]
        cached_expls = (
            expl_cache.get_user_explanations(uid, expected_ids)
            if (not args.no_cache_llm and not args.dry_run)
            else None
        )

        expl_map = {}
        prompt_files_map = {}
        prompt_hashes_map = {}

        if cached_expls is not None:
            logger.info(
                f"  [LLM Cache Hit] Reusing {len(cached_expls)} pre-computed explanations for user {uid}."
            )
            expl_map = cached_expls
            # Rebuild prompts for provenance; persist them only when requested.
            for held_it in user["held_out_items"]:
                iid = held_it["item_id"]
                target_item_dict = {"item_id": iid, "item_title": held_it["item_title"]}
                prompt_text, p_file = build_item_prompt(
                    user_id=uid,
                    source_domain_name=user["source_domain"],
                    target_domain_name=user["target_domain"],
                    source_history=user["source_history"],
                    target_history=user["target_history"],
                    target_item=target_item_dict,
                    prompts_dir=run_prompts_dir,
                    prompt_version=args.prompt_version,
                    include_few_shots=not args.no_few_shot,
                    generation_mode=args.generation_mode,
                    save_prompts=args.save_prompts,
                )
                prompt_files_map[iid] = p_file
                prompt_hashes_map[iid] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        else:
            logger.info(f"  Generating explanations with {args.model} item-by-item...")
            generated_list = []
            for it_idx, held_it in enumerate(user["held_out_items"], 1):
                iid = held_it["item_id"]
                title = held_it["item_title"]
                target_item_dict = {"item_id": iid, "item_title": title}

                prompt_text, p_file = build_item_prompt(
                    user_id=uid,
                    source_domain_name=user["source_domain"],
                    target_domain_name=user["target_domain"],
                    source_history=user["source_history"],
                    target_history=user["target_history"],
                    target_item=target_item_dict,
                    prompts_dir=run_prompts_dir,
                    prompt_version=args.prompt_version,
                    include_few_shots=not args.no_few_shot,
                    generation_mode=args.generation_mode,
                    save_prompts=args.save_prompts,
                )
                prompt_files_map[iid] = p_file
                prompt_hashes_map[iid] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

                try:
                    res_dict = ollama_client.generate_explanation(
                        prompt=prompt_text,
                        mock=args.dry_run,
                        expected_item=target_item_dict,
                        max_retries=1,
                    )
                    item_explanation = res_dict.get("explanation", "").strip()
                except Exception as e:
                    logger.error(f"  Item #{it_idx} ({iid}) error calling LLM: {e}")
                    item_explanation = ""

                expl_map[iid] = item_explanation
                generated_list.append({
                    "item_id": iid,
                    "item_title": title,
                    "explanation": item_explanation,
                })
                logger.info(
                    f"    Item #{it_idx}/{total_user_items} ({iid}) -> "
                    f"{'Generated' if item_explanation else 'Failed'} ({len(item_explanation)} chars)"
                )

            if not args.dry_run and not args.no_cache_llm:
                expl_cache.set_user_explanations(uid, generated_list)

        # Calculate metrics for each held-out item
        user_items_evaluated = []
        user_bleu = []
        user_r1 = []
        user_r2 = []
        user_rl = []

        for held_it in user["held_out_items"]:
            iid = held_it["item_id"]
            title = held_it["item_title"]
            ground_truth_text = held_it["ground_truth_review"]
            ground_truth_title = held_it.get("ground_truth_title", "")
            explanation = expl_map.get(iid, "")
            item_prompt_file = prompt_files_map.get(iid)

            if not explanation:
                logger.warning(f"  No explanation returned by LLM for item {iid}!")

            # Classify review length quintile (Scenario A: ignore < min_review_words)
            q_id, q_label, word_count = qm.classify_text(
                ground_truth_text,
                title=ground_truth_title if args.use_title_in_quintiles else None,
            )
            is_filtered_ultrashort = (q_id is None)

            # Evaluate syntactic metrics fast (BLEU, ROUGE)
            metrics = compute_syntactic_metrics(
                candidate_text=explanation,
                reference_text=ground_truth_text,
            )
            # Placeholder for sbert_similarity and bertscore (will be populated in batch evaluation)
            metrics["sbert_similarity"] = 0.0
            metrics["bertscore_p"] = 0.0
            metrics["bertscore_r"] = 0.0
            metrics["bertscore_f1"] = 0.0

            semantic_ref = format_reference_with_title(ground_truth_text, ground_truth_title)

            user_bleu.append(metrics["bleu"])
            user_r1.append(metrics["rouge1_f1"])
            user_r2.append(metrics["rouge2_f1"])
            user_rl.append(metrics["rougeL_f1"])

            global_bleu_scores.append(metrics["bleu"])
            global_r1_scores.append(metrics["rouge1_f1"])
            global_r2_scores.append(metrics["rouge2_f1"])
            global_rl_scores.append(metrics["rougeL_f1"])

            item_prompt_hash = prompt_hashes_map[iid]
            item_record = {
                "id_item": iid,
                "item_title": title,
                "user_review_title": ground_truth_title,
                "user_review_text": ground_truth_text,
                "review_word_count": word_count,
                "quintile": q_id,
                "quintile_label": q_label,
                "is_filtered_ultrashort": is_filtered_ultrashort,
                "llm_explanation": explanation,
                "metrics": metrics,
                "prompt_file": item_prompt_file,
                "prompt_sha256": item_prompt_hash,
                "explanation_source": "cache" if cached_expls is not None else ("mock" if args.dry_run else "generated"),
            }
            user_items_evaluated.append(item_record)
            all_evaluated_items.append(item_record)

            eval_items_queue.append({
                "item_record": item_record,
                "candidate_text": explanation,
                "reference_text": semantic_ref,
            })

        # User averages (syntactic for now, SBERT & BERTScore updated in batch step)
        avg_bleu = round(sum(user_bleu) / len(user_bleu), 4) if user_bleu else 0.0
        avg_r1 = round(sum(user_r1) / len(user_r1), 4) if user_r1 else 0.0
        avg_r2 = round(sum(user_r2) / len(user_r2), 4) if user_r2 else 0.0
        avg_rl = round(sum(user_rl) / len(user_rl), 4) if user_rl else 0.0

        user_prompt_files = [prompt_files_map[it["item_id"]] for it in user["held_out_items"]
                             if prompt_files_map.get(it["item_id"])]
        user_result = {
            "user_id": uid,
            "prompt_file": user_prompt_files[0] if user_prompt_files else run_prompts_dir,
            "prompt_files": user_prompt_files,
            "items": user_items_evaluated,
            "user_averages": {
                "avg_bleu": avg_bleu,
                "avg_rouge1_f1": avg_r1,
                "avg_rouge2_f1": avg_r2,
                "avg_rougeL_f1": avg_rl,
                "avg_sbert_similarity": 0.0,
                "avg_bertscore_p": 0.0,
                "avg_bertscore_r": 0.0,
                "avg_bertscore_f1": 0.0,
            },
        }
        all_user_results.append(user_result)

        logger.info(
            f"  User Syntactic Averages -> BLEU: {avg_bleu:.4f} | ROUGE-1: {avg_r1:.4f} | "
            f"ROUGE-2: {avg_r2:.4f} | ROUGE-L: {avg_rl:.4f}"
        )

    # Save any newly generated explanations to disk cache
    if not args.no_cache_llm and expl_cache.is_dirty:
        expl_cache.save()

    # 5.5 Free GPU VRAM: Unload LLM from Ollama and clear GPU memory
    if not args.dry_run:
        logger.info("\n" + "=" * 80)
        logger.info(" FREEING GPU VRAM (Unloading LLM from Ollama) ")
        logger.info("=" * 80)
        ollama_client.unload_all_models()
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                logger.info(
                    f"GPU VRAM available for embedding model: {free_bytes / (1024**2):.0f} MB free / {total_bytes / (1024**2):.0f} MB total."
                )
        except Exception as e:
            logger.debug(f"PyTorch CUDA cache clear note: {e}")

    # 6. Batch Semantic Evaluation (Sentence-BERT with disk cache)
    logger.info("\n" + "=" * 80)
    logger.info(" BATCH SEMANTIC EVALUATION (Sentence-BERT) ")
    logger.info("=" * 80)
    logger.info(f"Loading Sentence-BERT model: {args.sbert_model}...")
    sbert_model = get_sbert_model(
        model_name=args.sbert_model,
        max_seq_length=args.sbert_max_seq_length,
    )

    ref_cache = ReferenceEmbeddingCache(
        domain_pair=args.domain_pair,
        sbert_model_name=args.sbert_model,
    )

    all_candidates = [q["candidate_text"] for q in eval_items_queue]
    all_references = [q["reference_text"] for q in eval_items_queue]

    logger.info(
        f"Retrieving/Encoding {len(all_references)} reference reviews (cache enabled: {not args.no_cache_sbert})..."
    )
    ref_embs = ref_cache.get_or_compute_batch(
        reference_texts=all_references,
        sbert_model=sbert_model,
        batch_size=args.sbert_batch_size,
        use_cache=not args.no_cache_sbert,
    )

    logger.info(
        f"Batch-encoding {len(all_candidates)} LLM candidate explanations (batch_size={args.sbert_batch_size})..."
    )
    cand_embs = batch_compute_candidate_embeddings(
        candidate_texts=all_candidates,
        sbert_model=sbert_model,
        batch_size=args.sbert_batch_size,
    )

    logger.info("Computing cosine similarities via vectorized dot product...")
    sbert_similarities = batch_compute_cosine_similarities(
        cand_embs=cand_embs,
        ref_embs=ref_embs,
        candidate_texts=all_candidates,
    )

    global_sbert_scores = list(sbert_similarities)
    for q_idx, sim in enumerate(sbert_similarities):
        queue_entry = eval_items_queue[q_idx]
        queue_entry["item_record"]["metrics"]["sbert_similarity"] = sim

    # 6.5 Batch Semantic Evaluation (BERTScore via roberta-large)
    if not args.no_bertscore:
        logger.info("\n" + "=" * 80)
        logger.info(f" BATCH SEMANTIC EVALUATION (BERTScore: {args.bertscore_model}) ")
        logger.info("=" * 80)
        bert_scores = batch_compute_bert_score(
            candidate_texts=all_candidates,
            reference_texts=all_references,
            model_type=args.bertscore_model,
            batch_size=args.bertscore_batch_size,
            rescale_with_baseline=args.bertscore_rescale_baseline,
        )
        for q_idx, queue_entry in enumerate(eval_items_queue):
            queue_entry["item_record"]["metrics"]["bertscore_p"] = bert_scores["precision"][q_idx]
            queue_entry["item_record"]["metrics"]["bertscore_r"] = bert_scores["recall"][q_idx]
            queue_entry["item_record"]["metrics"]["bertscore_f1"] = bert_scores["f1"][q_idx]

        global_bert_p_scores = list(bert_scores["precision"])
        global_bert_r_scores = list(bert_scores["recall"])
        global_bert_f1_scores = list(bert_scores["f1"])
    else:
        global_bert_p_scores = []
        global_bert_r_scores = []
        global_bert_f1_scores = []

    # Update user-level averages for SBERT & BERTScore
    logger.info("\nUpdated User Averages with SBERT Similarity & BERTScore:")
    for u_res in all_user_results:
        u_sims = [it["metrics"]["sbert_similarity"] for it in u_res["items"]]
        u_avg_sbert = round(sum(u_sims) / len(u_sims), 4) if u_sims else 0.0
        u_res["user_averages"]["avg_sbert_similarity"] = u_avg_sbert

        if not args.no_bertscore:
            u_bp = [it["metrics"]["bertscore_p"] for it in u_res["items"]]
            u_br = [it["metrics"]["bertscore_r"] for it in u_res["items"]]
            u_bf1 = [it["metrics"]["bertscore_f1"] for it in u_res["items"]]
            u_res["user_averages"]["avg_bertscore_p"] = round(sum(u_bp) / len(u_bp), 4) if u_bp else 0.0
            u_res["user_averages"]["avg_bertscore_r"] = round(sum(u_br) / len(u_br), 4) if u_br else 0.0
            u_res["user_averages"]["avg_bertscore_f1"] = round(sum(u_bf1) / len(u_bf1), 4) if u_bf1 else 0.0
            bert_log_str = f" | BERTScore-R: {u_res['user_averages']['avg_bertscore_r']:.4f} | BERTScore-F1: {u_res['user_averages']['avg_bertscore_f1']:.4f}"
        else:
            bert_log_str = ""

        logger.info(
            f"  User {u_res['user_id']} -> SBERT Sim: {u_avg_sbert:.4f}{bert_log_str} | "
            f"BLEU: {u_res['user_averages']['avg_bleu']:.4f} | "
            f"ROUGE-1: {u_res['user_averages']['avg_rouge1_f1']:.4f} | ROUGE-L: {u_res['user_averages']['avg_rougeL_f1']:.4f}"
        )

    # 7. Global Averages
    macro_bleu = round(sum(global_bleu_scores) / len(global_bleu_scores), 4) if global_bleu_scores else 0.0
    macro_r1 = round(sum(global_r1_scores) / len(global_r1_scores), 4) if global_r1_scores else 0.0
    macro_r2 = round(sum(global_r2_scores) / len(global_r2_scores), 4) if global_r2_scores else 0.0
    macro_rl = round(sum(global_rl_scores) / len(global_rl_scores), 4) if global_rl_scores else 0.0
    macro_sbert = round(sum(global_sbert_scores) / len(global_sbert_scores), 4) if global_sbert_scores else 0.0

    global_averages_dict = {
        "macro_avg_bleu": macro_bleu,
        "macro_avg_rouge1_f1": macro_r1,
        "macro_avg_rouge2_f1": macro_r2,
        "macro_avg_rougeL_f1": macro_rl,
        "macro_avg_sbert_similarity": macro_sbert,
    }
    if not args.no_bertscore:
        macro_bert_p = round(sum(global_bert_p_scores) / len(global_bert_p_scores), 4) if global_bert_p_scores else 0.0
        macro_bert_r = round(sum(global_bert_r_scores) / len(global_bert_r_scores), 4) if global_bert_r_scores else 0.0
        macro_bert_f1 = round(sum(global_bert_f1_scores) / len(global_bert_f1_scores), 4) if global_bert_f1_scores else 0.0
        global_averages_dict["macro_avg_bertscore_p"] = macro_bert_p
        global_averages_dict["macro_avg_bertscore_r"] = macro_bert_r
        global_averages_dict["macro_avg_bertscore_f1"] = macro_bert_f1

    # 8. Stratified Metrics by Review Quintiles (excluding < min_review_words)
    valid_items = [it for it in all_evaluated_items if not it["is_filtered_ultrashort"]]
    filtered_items = [it for it in all_evaluated_items if it["is_filtered_ultrashort"]]

    quintile_breakdown = {}
    for q in qm.quintile_info["quintiles"]:
        qid = q["quintile"]
        label = q["label"]
        min_w = q["min_words"]
        max_w = q["max_words"]
        range_str = f"{min_w} - {max_w}w" if max_w else f">= {min_w}w"

        q_items = [it for it in valid_items if it["quintile"] == qid]
        cnt = len(q_items)
        pct = round(cnt / len(valid_items) * 100, 2) if valid_items else 0.0

        if cnt > 0:
            avg_w = round(sum(it["review_word_count"] for it in q_items) / cnt, 1)
            q_bleu = round(sum(it["metrics"]["bleu"] for it in q_items) / cnt, 4)
            q_r1 = round(sum(it["metrics"]["rouge1_f1"] for it in q_items) / cnt, 4)
            q_r2 = round(sum(it["metrics"]["rouge2_f1"] for it in q_items) / cnt, 4)
            q_rl = round(sum(it["metrics"]["rougeL_f1"] for it in q_items) / cnt, 4)
            q_sbert = round(sum(it["metrics"]["sbert_similarity"] for it in q_items) / cnt, 4)
            q_bert_p = round(sum(it["metrics"].get("bertscore_p", 0.0) for it in q_items) / cnt, 4) if not args.no_bertscore else 0.0
            q_bert_r = round(sum(it["metrics"].get("bertscore_r", 0.0) for it in q_items) / cnt, 4) if not args.no_bertscore else 0.0
            q_bert_f1 = round(sum(it["metrics"].get("bertscore_f1", 0.0) for it in q_items) / cnt, 4) if not args.no_bertscore else 0.0
        else:
            avg_w = 0.0
            q_bleu = q_r1 = q_r2 = q_rl = q_sbert = q_bert_p = q_bert_r = q_bert_f1 = 0.0

        q_dict = {
            "label": label,
            "range_words": range_str,
            "min_words": min_w,
            "max_words": max_w,
            "count": cnt,
            "percentage_of_valid": pct,
            "avg_words": avg_w,
            "avg_bleu": q_bleu,
            "avg_rouge1_f1": q_r1,
            "avg_rouge2_f1": q_r2,
            "avg_rougeL_f1": q_rl,
            "avg_sbert_similarity": q_sbert,
        }
        if not args.no_bertscore:
            q_dict["avg_bertscore_p"] = q_bert_p
            q_dict["avg_bertscore_r"] = q_bert_r
            q_dict["avg_bertscore_f1"] = q_bert_f1

        quintile_breakdown[qid] = q_dict

    macro_valid_bleu = round(sum(it["metrics"]["bleu"] for it in valid_items) / len(valid_items), 4) if valid_items else 0.0
    macro_valid_r1 = round(sum(it["metrics"]["rouge1_f1"] for it in valid_items) / len(valid_items), 4) if valid_items else 0.0
    macro_valid_r2 = round(sum(it["metrics"]["rouge2_f1"] for it in valid_items) / len(valid_items), 4) if valid_items else 0.0
    macro_valid_rl = round(sum(it["metrics"]["rougeL_f1"] for it in valid_items) / len(valid_items), 4) if valid_items else 0.0
    macro_valid_sbert = round(sum(it["metrics"]["sbert_similarity"] for it in valid_items) / len(valid_items), 4) if valid_items else 0.0

    macro_valid_metrics_dict = {
        "macro_avg_bleu": macro_valid_bleu,
        "macro_avg_rouge1_f1": macro_valid_r1,
        "macro_avg_rouge2_f1": macro_valid_r2,
        "macro_avg_rougeL_f1": macro_valid_rl,
        "macro_avg_sbert_similarity": macro_valid_sbert,
    }
    if not args.no_bertscore:
        macro_valid_metrics_dict["macro_avg_bertscore_p"] = round(sum(it["metrics"].get("bertscore_p", 0.0) for it in valid_items) / len(valid_items), 4) if valid_items else 0.0
        macro_valid_metrics_dict["macro_avg_bertscore_r"] = round(sum(it["metrics"].get("bertscore_r", 0.0) for it in valid_items) / len(valid_items), 4) if valid_items else 0.0
        macro_valid_metrics_dict["macro_avg_bertscore_f1"] = round(sum(it["metrics"].get("bertscore_f1", 0.0) for it in valid_items) / len(valid_items), 4) if valid_items else 0.0

    quintile_metrics = {
        "min_words_filter": args.min_review_words,
        "total_items_evaluated": len(all_evaluated_items),
        "valid_items_evaluated": len(valid_items),
        "filtered_ultrashort_items": len(filtered_items),
        "macro_avg_valid_items": macro_valid_metrics_dict,
        "by_quintile": quintile_breakdown,
    }

    final_report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "domain_pair": args.domain_pair,
        "source_domain": users_data[0]["source_domain"],
        "target_domain": users_data[0]["target_domain"],
        "model": args.model,
        "prompt_version": args.prompt_version,
        "generation_mode": args.generation_mode,
        "no_few_shot": args.no_few_shot,
        "generation_prompt": prompt_metadata,
        "sbert_model": args.sbert_model,
        "bertscore_model": args.bertscore_model if not args.no_bertscore else None,
        "bertscore_rescale_with_baseline": args.bertscore_rescale_baseline if not args.no_bertscore else None,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "sampling_seed": args.seed,
        "inference_seed": args.inference_seed,
        "split_fingerprints": split_fingerprints,
        "cohort_manifest": os.path.abspath(args.cohort_manifest) if args.cohort_manifest else None,
        "cohort_sha256": manifest["sha256"] if manifest else None,
        "allow_oversized_existing_cohorts": args.allow_oversized_existing_cohorts if args.cohort_manifest else None,
        "prompt_budget": token_budget,
        "tokenizer_metadata": tokenizer_metadata,
        "selection_audit": selection_audit,
        "selected_user_ids": [user["user_id"] for user in users_data],
        "temperature": args.temperature,
        "rating_threshold": args.rating_threshold,
        "min_review_words": args.min_review_words,
        "use_title_in_quintiles": args.use_title_in_quintiles,
        "num_users": len(users_data),
        "total_held_out_items_evaluated": len(global_bleu_scores),
        "prompts_dir": run_prompts_dir,
        "save_prompts": args.save_prompts,
        "users": all_user_results,
        "global_averages": global_averages_dict,
        "quintile_metrics": quintile_metrics,
    }

    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    # Generate companion Markdown report in the same domain directory
    generate_markdown_report(final_report, md_filepath)

    print("\n" + "=" * 95)
    print(" VALIDATION RESULTS SUMMARY")
    print("=" * 95)
    print(f"Total Users Evaluated:           {len(users_data)}")
    print(f"Total Held-Out Items Evaluated:  {len(global_bleu_scores)}")
    print(f"Prompt Version:                  {args.prompt_version}")
    print(f"Generation Mode:                 {args.generation_mode}")
    print(f"Few-Shot Demonstrations:         {'Disabled (--no_few_shot)' if args.no_few_shot else 'Enabled'}")
    print(f"Macro Average BLEU:              {macro_bleu:.4f}")
    print(f"Macro Average ROUGE-1 (F1):      {macro_r1:.4f}")
    print(f"Macro Average ROUGE-2 (F1):      {macro_r2:.4f}")
    print(f"Macro Average ROUGE-L (F1):      {macro_rl:.4f}")
    print(f"Macro Average SBERT Similarity:  {macro_sbert:.4f}")
    if not args.no_bertscore:
        print(f"Macro Average BERTScore (Recall):{macro_bert_r:.4f}")
        print(f"Macro Average BERTScore (F1):    {macro_bert_f1:.4f}")
        print(f"Macro Average BERTScore (Prec):  {macro_bert_p:.4f}")
    print(f"Saved Results JSON:              {output_filepath}")
    print(f"Saved Results Markdown:          {md_filepath}")
    print(f"Saved Prompts Directory:         {run_prompts_dir or 'Disabled (--no_save_prompts)'}")
    print("=" * 95)

    print("\n" + "=" * 105)
    print(f" EVALUATION METRICS STRATIFIED BY REVIEW QUINTILES (Min Words >= {args.min_review_words})")
    print("=" * 105)
    if not args.no_bertscore:
        print(f"{'Quintile':<10} {'Label':<12} {'Range':<15} {'Count':<7} {'Avg W':<7} {'BLEU':<8} {'ROUGE-1':<9} {'ROUGE-L':<9} {'SBERT':<8} {'BERT-R':<8} {'BERT-F1':<8}")
        print("-" * 105)
        for qid in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
            qdata = quintile_breakdown[qid]
            print(
                f"{qid:<10} {qdata['label']:<12} {qdata['range_words']:<15} {qdata['count']:<7} "
                f"{qdata['avg_words']:<7.1f} {qdata['avg_bleu']:<8.4f} {qdata['avg_rouge1_f1']:<9.4f} "
                f"{qdata['avg_rougeL_f1']:<9.4f} {qdata['avg_sbert_similarity']:<8.4f} "
                f"{qdata.get('avg_bertscore_r', 0.0):<8.4f} {qdata.get('avg_bertscore_f1', 0.0):<8.4f}"
            )
        print("-" * 105)
        print(
            f"{'Overall Valid':<38} {len(valid_items):<7} {'-':<7} "
            f"{macro_valid_bleu:<8.4f} {macro_valid_r1:<9.4f} {macro_valid_rl:<9.4f} {macro_valid_sbert:<8.4f} "
            f"{macro_valid_metrics_dict.get('macro_avg_bertscore_r', 0.0):<8.4f} {macro_valid_metrics_dict.get('macro_avg_bertscore_f1', 0.0):<8.4f}"
        )
    else:
        print(f"{'Quintile':<10} {'Label':<12} {'Range':<15} {'Count':<8} {'Avg Words':<11} {'BLEU':<10} {'ROUGE-1':<10} {'ROUGE-2':<10} {'ROUGE-L':<10} {'SBERT Sim':<10}")
        print("-" * 95)
        for qid in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
            qdata = quintile_breakdown[qid]
            print(
                f"{qid:<10} {qdata['label']:<12} {qdata['range_words']:<15} {qdata['count']:<8} "
                f"{qdata['avg_words']:<11.1f} {qdata['avg_bleu']:<10.4f} {qdata['avg_rouge1_f1']:<10.4f} "
                f"{qdata['avg_rouge2_f1']:<10.4f} {qdata['avg_rougeL_f1']:<10.4f} {qdata['avg_sbert_similarity']:<10.4f}"
            )
        print("-" * 95)
        print(
            f"{'Overall (Valid >= ' + str(args.min_review_words) + 'w)':<39} {len(valid_items):<8} "
            f"{'-':<11} {macro_valid_bleu:<10.4f} {macro_valid_r1:<10.4f} {macro_valid_r2:<10.4f} {macro_valid_rl:<10.4f} {macro_valid_sbert:<10.4f}"
        )
    print(
        f"{'Filtered Ultra-Short (< ' + str(args.min_review_words) + 'w)':<39} {len(filtered_items):<8} "
        f"(Excluded from quintile evaluation)"
    )
    print("=" * 105 + "\n")



if __name__ == "__main__":
    main()
