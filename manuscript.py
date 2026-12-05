"""Model matrix and sensor protocol for a WHAR-based manuscript replication."""
from dataclasses import dataclass, field, replace
from itertools import product


DATASETS = ("dg", "dsads", "pamap2", "oppo", "skodar", "hapt", "motionsense", "mhealth")
MULTI_MODAL = ("dsads", "pamap2", "oppo", "motionsense", "mhealth")
STUDIES = ("headline", "replacement", "placement", "ablation", "modality", "window", "backbone", "efficiency")
KAN = ("kan", "efficientkan", "fastkan", "wavkan", "fourierkan", "larctankan")
BASELINE = ("linear", "linear", "linear")
HYBRID = ("efficientkan", "linear", "larctankan")


@dataclass(frozen=True)
class Case:
    dataset: str
    seed: int
    profile: str = "acc"
    model: str = "mlphar"
    embedding: str = "linear"
    mixer: str = "linear"
    classifier: str = "linear"
    features: str = "conv"
    dim: int = 16


@dataclass
class PlannedRun:
    case: Case
    studies: list[str] = field(default_factory=list)


def plan(datasets, seeds, studies):
    runs = {}

    def add(study, selected, modules=BASELINE, **options):
        for dataset, seed in product(selected, seeds):
            if dataset in datasets:
                settings = options.copy()
                if dataset == "dsads" and settings.get("profile") in ("imu5", "imu10"):
                    settings["profile"] = "imu"  # Source trials and historical configs cap at 5 s.
                case = Case(dataset, seed, embedding=modules[0], mixer=modules[1],
                            classifier=modules[2], **settings)
                run = runs.setdefault(case, PlannedRun(case))
                if study not in run.studies:
                    run.studies.append(study)

    for study in studies:
        if study == "headline":
            for modules in (BASELINE, HYBRID):
                add(study, DATASETS, modules)
        elif study == "replacement":
            for variant in ("linear", *KAN):
                add(study, DATASETS, (variant,) * 3)
        elif study in ("placement", "ablation"):
            anchor = BASELINE if study == "placement" else HYBRID
            variants = KAN if study == "placement" else ("linear", *KAN[1:])
            add(study, DATASETS, BASELINE)
            for position, variant in product(range(3), variants):
                modules = list(anchor)
                modules[position] = variant
                add(study, DATASETS, modules)
        elif study in ("modality", "window"):
            profiles = ("acc", "imu", "multi") if study == "modality" else ("imu", "imu5", "imu10")
            selected = MULTI_MODAL if study == "modality" else DATASETS
            for profile, modules in product(profiles, (BASELINE, HYBRID)):
                add(study, selected, modules, profile=profile)
        elif study == "backbone":
            for baseline, hybrid in (
                ("mcnn", "kanboost_mcnn"),
                ("deepconvlstm", "kanboost_deepconvlstm"),
                ("tinyhar", "kanboost"),
            ):
                add(study, DATASETS, profile="imu", model=baseline)
                for features, classifier in (
                    ("efficientkan", "linear"), ("conv", "larctankan"),
                    ("efficientkan", "larctankan"),
                ):
                    add(study, DATASETS, ("linear", "linear", classifier),
                        profile="imu", model=hybrid, features=features)
        elif study == "efficiency":
            for dim in (8, 16, 24, 32, 40):
                add(study, DATASETS, profile="imu", dim=dim)
            for grid in range(1, 7):
                modules = HYBRID if grid == 5 else (f"efficientkan_grid{grid}", "linear", "larctankan")
                add(study, DATASETS, modules, profile="imu")
    return list(runs.values())


def group_by_configuration(runs):
    """Group the planned cases that differ only by dataset into one GPU task."""
    groups = {}
    for run in runs:
        configuration = replace(run.case, dataset="")
        groups.setdefault(configuration, []).append(run)
    return list(groups.values())


def _axes(*stems, separator="_"):
    return [f"{stem}{separator}{axis}" for stem in stems for axis in "xyz"]


def stage_cluster_recordings(dataset, root, cache):
    """Reuse the cluster's existing raw recordings in WHAR's expected layout."""
    if not root.is_dir() or any(
        item.is_file() and not item.is_symlink() and not item.name.startswith(".")
        and "hash" not in item.name and not item.name.endswith(".part")
        for item in cache.rglob("*")
    ):
        return
    layouts = {
        "dg": ("Daphnet_Dataset/dataset", "dataset_fog_release/dataset", "*.txt"),
        "dsads": ("DSADS_Dataset", "data", "*.txt"),
        "pamap2": ("PAMAP2_Dataset/Protocol", "PAMAP2_Dataset/PAMAP2_Dataset/Protocol", "subject*.dat"),
        "oppo": ("Opportunity_Dataset/dataset", "OpportunityUCIDataset/dataset", "*.dat"),
        "skodar": ("Skoda HAR Dataset", "", "dataset_cp_2007_12.mat"),
        "hapt": ("HAPThar_Dataset/RawData", "RawData", "*.txt"),
        "mhealth": ("Mhealth_Dataset", "MHEALTHDATASET", "mHealth_subject*.log"),
    }
    # The legacy MotionSense tree contains one stream. WHAR downloads the
    # upstream archive to obtain all three streams needed by its parser.
    if dataset not in layouts:
        return
    source_path, destination_path, pattern = layouts[dataset]
    source = root / source_path
    for original in source.rglob(pattern):
        if original.name.startswith(".") or not original.is_file():
            continue
        link = cache / destination_path / original.relative_to(source)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink() and not link.exists():
            link.symlink_to(original.resolve())


def configure_dataset(cfg, dataset, profile):
    """Apply the manuscript geometry and explicit channel/label assumptions."""
    imu = {
        "dg": _axes("thigh_acc"),
        "dsads": [f"RA_{axis}{sensor}" for sensor in ("acc", "gyro", "mag") for axis in "xyz"],
        "pamap2": _axes("hand_acc", "hand_gyro"),
        "oppo": _axes("IMU_RLA_acc", "IMU_RLA_gyro", "IMU_RLA_mag"),
        "skodar": _axes("right_acc_sensor02"),
        "hapt": _axes("acc", "gyro"),
        "motionsense": _axes("userAcceleration", "rotationRate", separator="."),
        "mhealth": _axes("rarm_acc", "rarm_gyro"),
    }
    channels = imu[dataset]
    if profile == "acc":
        channels = channels[:3]
    elif profile == "multi":
        channels = {
            "dsads": cfg.available_channels,
            "pamap2": _axes(*(f"{position}_{sensor}"
                              for position in ("hand", "chest", "ankle") for sensor in ("acc", "gyro"))),
            "oppo": [name for name in cfg.available_channels if name.startswith("IMU_")
                     and "_quat_" not in name],
            "motionsense": cfg.available_channels[:12],
            "mhealth": _axes("lankle_acc", "lankle_gyro", "rarm_acc", "rarm_gyro"),
        }[dataset]
    cfg.selected_channels = channels
    if dataset == "oppo":
        from whar_datasets.config.activity_name_utils import canonicalize_activity_name_list
        from whar_datasets.config.cfg_opportunity import ML_BOTH_ARMS_MAP

        cfg.activity_id_col = "ML_Both_Arms"
        cfg.num_of_activities = len(ML_BOTH_ARMS_MAP)
        cfg.available_activities = canonicalize_activity_name_list(list(ML_BOTH_ARMS_MAP.values()))
        cfg.selected_activities = None
    elif dataset == "mhealth":
        cfg.selected_activities = None

    rate, seconds, tokens = {
        "dg": (64, 1, (4, 16)), "dsads": (25, 5, (5, 25)),
        "pamap2": (33, 3, (9, 11)), "oppo": (30, 1, (3, 10)),
        "skodar": (30, 3, (5, 18)), "hapt": (50, 2.56, (8, 16)),
        "motionsense": (50, 2.56, (8, 16)), "mhealth": (50, 2.56, (8, 16)),
    }[dataset]
    if profile in ("imu5", "imu10") and dataset != "dsads":
        seconds = int(profile[3:])
        rate = 30
        tokens = (10, 3 * seconds)
    cfg.resampling_freq = rate if rate != cfg.sampling_freq else cfg.resampling_freq
    cfg.window_time = seconds
    return tokens
