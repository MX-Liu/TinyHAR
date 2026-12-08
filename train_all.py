import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
from itertools import product
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_DATASETS = (
    "dg", "uschad", "pamap2", "skodar", "dsads",
    "hapt", "oppo", "wisdm", "motionsense", "mhealth",
)


def run_dataset(dataset, args, manuscript_run=None, *, thread_limit=None):
    script = Path(__file__).with_name("train.py").resolve()
    command = [sys.executable, "-u", str(script), "--data_name", dataset]
    for key in (
        "model", "seed", "cross_channel_interaction_type", "embeding_type",
        "feature_extraction_type", "modality", "mix_type", "cls_type",
        "token_type", "dim", "epochs",
    ):
        command.extend([f"--{key}", str(getattr(args, key))])
    if args.wandb:
        command.append("--wandb")
    for key in ("wandb_project", "dataset_source", "datasets_dir"):
        value = getattr(args, key)
        if value is not None:
            command.extend(["--" + key.replace("_", "-"), value])
    result_dir = None
    if manuscript_run is not None:
        case = manuscript_run.case
        command.extend(["--manuscript-profile", case.profile])
        if "efficiency" in manuscript_run.studies:
            command.append("--profile-model")
        run_dir = Path(os.environ["TINYHAR_RUN_DIR"])
        if args.group_datasets:
            run_dir /= dataset
            result_dir = run_dir
        run_dir = script.parent / run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        metadata = asdict(manuscript_run)
        metadata["epochs"] = args.epochs
        case_path = run_dir / "case.json"
        if case_path.exists():
            if json.loads(case_path.read_text()) != metadata:
                raise ValueError(f"{case_path}: task directory already belongs to a different case")
        else:
            case_path.write_text(json.dumps(metadata, indent=2) + "\n")
    elif args.manuscript_profile is not None:
        command.extend(["--manuscript-profile", args.manuscript_profile])
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        run_root = Path(os.environ.get("TINYHAR_RUN_DIR") or Path("Run_logs/jobs") / job_id)
        result_dir = run_root / dataset
    env = None if result_dir is None else {**os.environ, "TINYHAR_RUN_DIR": str(result_dir)}
    print(f"Starting {dataset} (model={args.model}, seed={args.seed}, "
          f"features={args.feature_extraction_type})", flush=True)
    if thread_limit is None:
        return subprocess.run(command, cwd=script.parent, env=env, check=False).returncode

    # Keep Slurm's CUDA device assignment and divide the task's CPU threads.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(thread_limit)
    log_path = script.parent / result_dir / "console.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{dataset} output: {log_path}", flush=True)
    with log_path.open("a", buffering=1) as log:
        status = subprocess.run(command, cwd=script.parent, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False).returncode
    print(f"{dataset} exited with status {status}", flush=True)
    return status


if __name__ == "__main__":

    # Reproducibility: Ensure subprocesses have the same seed
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model', type=str, default='tinyhar',
                        help='model selection.')
    parser.add_argument('--seed', type=int,
                        help='seed selection.')
    parser.add_argument('--cross_channel_interaction_type', type=str, default='transformer',
                        help='cross_channel_interaction_type selection.')
    ## config the mlphar
    parser.add_argument('--embeding_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--mix_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    
    parser.add_argument('--cls_type', type=str, default="linear",
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--token_type', type=str, default="identity",
                        help=' "identity", "rope", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--feature_extraction_type',
                        help=' "kan", "efficientkan", "fastkan", "fourierkan", "wavkan", "larctankan", "linear"' )
    parser.add_argument('--modality', type=str, default="acc_mix", 
                        help=' "acc_mix", "imu_mix"')
    parser.add_argument('--dim', type=int, help="Embedding width (default: 6 for reference MLP-HAR, 16 otherwise).")
    parser.add_argument("--wandb", action="store_true", help="Log experiments to Weights & Biases.")
    parser.add_argument("--wandb-project", help="Enable W&B and override WANDB_PROJECT (default: tinyhar).")
    parser.add_argument("--dataset-source", choices=("auto", "whar", "legacy"), default="auto")
    parser.add_argument("--datasets-dir", help="WHAR download and cache directory (default: ./datasets).")
    parser.add_argument("--datasets", nargs="+",
                        help="Dataset IDs to run on the allocated GPU.")
    parser.add_argument("--sweep", action="store_true", help="Run one dataset/seed/feature combination per array task.")
    parser.add_argument("--array-size", action="store_true", help=argparse.SUPPRESS)
    from manuscript import DATASETS as PAPER_DATASETS, MULTI_MODAL, STUDIES, group_by_configuration, plan
    parser.add_argument("--study", nargs="+", choices=("all", *STUDIES, "reference"),
                        help="Run the manuscript replication matrix or selected studies.")
    parser.add_argument("--manuscript-profile", choices=("acc", "imu", "multi", "imu5", "imu10"),
                        help="Run one model on selected datasets using a manuscript sensor profile.")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum training epochs per fold.")
    parser.add_argument("--list-cases", action="store_true", help="Print manuscript tasks as JSON and exit.")
    parser.add_argument("--case-index", type=int, help="Run only the given zero-based case from a manuscript study plan.")
    parser.add_argument("--group-datasets", action="store_true",
                        help="Run matching manuscript configurations across datasets on one GPU per array task.")
    parser.add_argument("--dataset-workers", type=int, default=1,
                        help="Maximum concurrent datasets on one GPU within a grouped task or manuscript profile run.")
    parser.add_argument("--array-offset", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.case_index is not None and not args.study:
        parser.error("--case-index requires --study.")
    if args.group_datasets and not args.study:
        parser.error("--group-datasets requires --study.")
    if args.dataset_workers < 1:
        parser.error("--dataset-workers must be positive.")
    if args.dataset_workers > 1 and not (args.group_datasets or args.manuscript_profile):
        parser.error("Multiple dataset workers require --group-datasets or --manuscript-profile.")
    profile_datasets = MULTI_MODAL if args.manuscript_profile == "multi" else PAPER_DATASETS
    default_datasets = profile_datasets if args.study or args.manuscript_profile else DEFAULT_DATASETS
    args.datasets = tuple(dict.fromkeys(args.datasets or default_datasets))
    if args.manuscript_profile is not None:
        if args.study or args.sweep or args.dataset_source == "legacy":
            parser.error("--manuscript-profile requires a WHAR run without --study or --sweep.")
        if unknown := set(args.datasets) - set(profile_datasets):
            parser.error(f"Datasets unsupported by the {args.manuscript_profile} profile: {', '.join(sorted(unknown))}")
        args.dataset_source = "whar"
    manuscript_task = None
    if args.study:
        unknown = set(args.datasets) - set(PAPER_DATASETS)
        if unknown or args.dataset_source == "legacy":
            parser.error("Manuscript studies require WHAR and one or more manuscript dataset IDs.")
        studies = STUDIES if "all" in args.study else args.study
        seeds = (args.seed,) if args.seed is not None else range(1, 6)
        runs = plan(args.datasets, seeds, studies)
        if not runs:
            parser.error("No manuscript cases match these datasets and studies.")
        if args.case_index is not None:
            if not 0 <= args.case_index < len(runs):
                parser.error(f"--case-index must be between 0 and {len(runs) - 1}.")
            runs = [runs[args.case_index]]
        if args.list_cases:
            print(json.dumps([asdict(run) for run in runs], indent=2))
            sys.exit(0)
        tasks = group_by_configuration(runs) if args.group_datasets else [[run] for run in runs]
        if args.array_size:
            print(len(tasks))
            sys.exit(0)
        try:
            local_index = int(os.environ["SLURM_ARRAY_TASK_ID"])
            index = args.array_offset + local_index
            if min(args.array_offset, local_index) < 0:
                raise ValueError
            manuscript_task = tasks[index]
        except (KeyError, ValueError, IndexError):
            parser.error("Submit manuscript runs through run_manuscript.sh.")
        case = manuscript_task[0].case
        args.model, args.seed, args.dim = case.model, case.seed, case.dim
        args.embeding_type, args.mix_type, args.cls_type = case.embedding, case.mixer, case.classifier
        args.feature_extraction_type, args.token_type = case.features, "identity"
        args.dataset_source = "whar"
        if not os.environ.get("TINYHAR_RUN_DIR"):
            parser.error("The manuscript launcher must supply TINYHAR_RUN_DIR.")
    elif args.list_cases:
        parser.error("--list-cases requires --study")
    elif args.sweep:
        seeds = (args.seed,) if args.seed is not None else range(1, 6)
        features = (args.feature_extraction_type,) if args.feature_extraction_type else ("conv", "linear", "fan")
        cases = list(product(features, seeds, args.datasets))
        if args.array_size:
            print(len(cases))
            sys.exit(0)
        try:
            index = int(os.environ["SLURM_ARRAY_TASK_ID"])
            if min(index, args.array_offset) < 0:
                raise ValueError
            args.feature_extraction_type, args.seed, dataset = cases[args.array_offset + index]
        except (KeyError, ValueError, IndexError):
            parser.error("Expected SLURM_ARRAY_TASK_ID between 0 and " + str(len(cases) - 1))
        args.datasets = (dataset,)
    else:
        if args.array_size:
            parser.error("--array-size requires --sweep")
        args.seed = args.seed if args.seed is not None else 1
        args.feature_extraction_type = args.feature_extraction_type or "conv"

    if args.dim is None:
        args.dim = 6 if args.model == "mlphar_reference" else 16
    cases = ([(run.case.dataset, run) for run in manuscript_task] if manuscript_task is not None
             else [(dataset, None) for dataset in args.datasets])
    workers = min(args.dataset_workers, len(cases))
    if workers == 1:
        failed = [dataset for dataset, run in cases if run_dataset(dataset, args, run) != 0]
    else:
        available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", available_cpus))
        threads = max(1, min(available_cpus, allocated_cpus) // workers)
        print(f"Running up to {workers} datasets on one GPU with {threads} CPU thread(s) per dataset", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(run_dataset, dataset, args, run, thread_limit=threads): dataset
                    for dataset, run in cases}
            failed = sorted(jobs[job] for job in as_completed(jobs) if job.result() != 0)
    if failed:
        parser.exit(1, "Failed datasets: " + ", ".join(failed) + "\n")
