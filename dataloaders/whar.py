"""Adapt WHAR Datasets' split-specific samples to TinyHAR's batch format."""

from collections import Counter
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from math import isqrt
from os import getenv
from pathlib import Path

from torch.utils.data import Dataset


_DATASET_ALIASES = {
    "dg": "daphnet",
    "motionsense": "motion_sense",
    "oppo": "opportunity",
    "rw": "real_world",
    "skodar": "skoda",
    "uschad": "usc_had",
}


@contextmanager
def _cache_lock(path):
    # The upstream cache writes several files per stage, so concurrent jobs
    # sharing a path must finish the whole stage before another job reads it.
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class _WindowSubset(Dataset):
    def __init__(self, adapter, indices, labels):
        self.adapter = adapter
        self.indices = indices
        self.labels = labels

    @property
    def act_weights(self):
        labels = [self.adapter.loader.get_activity_label(index) for index in self.indices]
        counts = Counter(labels)
        return [1.0 / counts[label] for label in labels]

    @property
    def class_counts(self):
        return Counter(self.labels[self.adapter.loader.get_activity_label(index)] for index in self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        activity, sample = self.adapter[self.indices[index]]
        label = self.labels[int(activity)]
        return sample.unsqueeze(0), label, label


class _MappedSamples:
    """Use WHAR Loader's dictionary lookup with a single open array store."""

    def __init__(self, store):
        self.store = store

    def __getitem__(self, window_id):
        return self.store.get(window_id)


def _manuscript_windows(pre, cfg, key, dataset_name):
    """Reuse the parsed recordings while giving each geometry a separate cache."""
    from whar_datasets.processing.steps.windowing_step import WindowingStep
    from manuscript import stage_cluster_recordings

    with _cache_lock(pre.dataset_dir / ".tinyhar-preprocess.lock"):
        raw_root = Path(getenv("TINYHAR_RAW_DATASETS_DIR", "/ds/other/har/datasets/datasets"))
        stage_cluster_recordings(dataset_name, raw_root, pre.data_dir)
        for step in pre.steps[:-1]:
            step.run(False)

    directory = pre.dataset_dir / "profiles" / key
    metadata = directory / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    windows = directory / "windows"
    windows.mkdir(exist_ok=True)
    step = WindowingStep(cfg, metadata, pre.sessions_dir, windows, dependent_on=[pre.parsing_step])
    with _cache_lock(directory / ".tinyhar-windowing.lock"):
        for filename in ("activity_df.parquet", "session_df.parquet"):
            link = metadata / filename
            if not link.is_symlink():
                link.symlink_to((pre.metadata_dir / filename).resolve())
        step.run(False)
        activities, sessions, index, _ = step.load_output()

    # Post-processing uses these attributes to locate this geometry's artifacts.
    pre.dataset_dir, pre.metadata_dir, pre.windows_dir = directory, metadata, windows
    pre.windowing_step = step
    return activities, sessions, index


class WHARData:
    def __init__(self, args, datasets_dir, channels=None, manuscript_profile=None):
        try:
            from whar_datasets import (
                KFoldSplitter, Loader, LOSOSplitter, PostProcessingPipeline,
                PreProcessingPipeline, TorchAdapter, WHARDatasetID, get_dataset_cfg,
            )
        except ModuleNotFoundError as error:
            if error.name != "whar_datasets":
                raise
            raise RuntimeError(
                "Install the WHAR backend with python -m pip install -r requirements-whar.txt."
            ) from error

        dataset_name = _DATASET_ALIASES.get(args.data_name, args.data_name)
        try:
            dataset_id = WHARDatasetID(dataset_name)
        except ValueError as error:
            raise ValueError(f"{args.data_name!r} is unavailable through WHAR Datasets. "
                             "Use an upstream dataset ID or --dataset-source legacy.") from error

        if manuscript_profile is not None:
            cache_root = Path(datasets_dir) / "manuscript-replication"
            # Keep locomotion preprocessing separate from the previous Opportunity gesture cache.
            datasets_dir = str(cache_root / "locomotion" if dataset_name == "opportunity" else cache_root)
        self.cfg = get_dataset_cfg(dataset_id, datasets_dir)
        self.training_seed = args.seed
        self.cfg.seed = 0 if manuscript_profile is not None else args.seed
        self.cfg.val_percentage = 1 - args.train_vali_quote
        self.cfg.strict_train_val_separation = True
        self.cfg.in_memory = False
        self.cfg.transform = None
        if channels is not None:
            unknown = set(channels).difference(self.cfg.available_channels)
            if unknown or len(set(channels)) != len(channels):
                raise ValueError(f"Invalid WHAR channel selection {channels}. "
                                 f"Available channels: {self.cfg.available_channels}")
            self.cfg.selected_channels = channels

        if manuscript_profile is not None:
            from manuscript import configure_dataset

            self.token_shape = configure_dataset(self.cfg, args.data_name, manuscript_profile)
        single_subject = self.cfg.num_of_subjects == 1
        if single_subject and manuscript_profile is None:
            # WHAR's K-fold splitter shuffles windows. Disjoint windows prevent
            # raw samples from being shared between its test and training folds.
            self.cfg.window_overlap = 0
            self.cfg.num_folds = 5
            self.exp_mode = "WHAR-KFold"
        else:
            self.exp_mode = "WHAR-LOSO"

        geometry = self.cfg.model_dump_json(exclude={"datasets_dir", "seed"})
        geometry_key = sha256(geometry.encode()).hexdigest()[:10]
        self.pre = PreProcessingPipeline(self.cfg)
        if manuscript_profile is None:
            with _cache_lock(self.pre.dataset_dir / ".tinyhar-preprocess.lock"):
                self.activities, self.sessions, self.windows = self.pre.run()
        else:
            self.activities, self.sessions, self.windows = _manuscript_windows(
                self.pre, self.cfg, geometry_key, args.data_name
            )
        if self.windows.empty:
            raise ValueError(f"{dataset_name}: WHAR preprocessing produced no complete windows.")
        active_sessions = self.sessions[self.sessions["session_id"].isin(self.windows["session_id"])]
        subjects = sorted(active_sessions["subject_id"].unique().tolist())
        split_sessions = self.sessions
        if manuscript_profile is not None and args.data_name == "motionsense":
            if len(subjects) != 24:
                raise ValueError("The manuscript MotionSense profile requires all 24 subjects.")
            groups = {subject: position // 4 for position, subject in enumerate(subjects)}
            split_sessions = self.sessions.assign(subject_id=self.sessions["subject_id"].map(groups))
            splitter = LOSOSplitter(self.cfg, subject_ids=list(range(6)))
            self.exp_mode = "WHAR-MotionSense-six-groups"
        elif manuscript_profile is not None and args.data_name == "skodar":
            # Use five session-disjoint folds, balanced across activity labels.
            ordered = active_sessions.sort_values(["activity_id", "session_id"])
            groups = dict(zip(ordered["session_id"], (index % 5 for index in range(len(ordered)))))
            split_sessions = self.sessions.assign(subject_id=self.sessions["session_id"].map(groups))
            splitter = LOSOSplitter(self.cfg, subject_ids=list(range(5)))
            self.exp_mode = "WHAR-Skoda-five-session-groups"
        elif single_subject:
            splitter = KFoldSplitter(self.cfg)
        elif len(subjects) >= 2:
            splitter = LOSOSplitter(self.cfg, subject_ids=subjects)
        else:
            raise ValueError(f"{dataset_name}: LOSO requires windows from at least two subjects.")
        self.splits = splitter.get_splits(split_sessions, self.windows)
        for split in self.splits:
            if not (split.train_indices and split.val_indices and split.test_indices):
                raise ValueError(f"{dataset_name}: WHAR split {split.identifier} has an empty partition.")
        self.num_of_cv = len(self.splits)
        self.index_of_cv = 0

        active_labels = sorted(active_sessions["activity_id"].unique())
        activity_names = self.activities.set_index("activity_id")["activity_name"]
        label_ids = active_labels
        expected_classes = len(self.activities)
        if manuscript_profile is not None and dataset_name in {"opportunity", "skoda", "mhealth"}:
            selected = self.cfg.selected_activities or self.cfg.available_activities
            expected_classes = len(selected)
            label_ids = sorted(activity_names[activity_names.isin(selected)].index)
            if len(label_ids) != expected_classes:
                raise ValueError(f"{dataset_name}: expected all {expected_classes} historical activity labels.")
        self.labels = {int(label): index for index, label in enumerate(label_ids)}
        args.whar_activity_names = [str(activity_names.loc[label]) for label in label_ids]
        if manuscript_profile is not None and len(active_labels) < expected_classes:
            print(
                f"{dataset_name}: {manuscript_profile} windows cover "
                f"{len(active_labels)} of {expected_classes} selected classes."
            )
        self.loader_type = Loader
        self.post_type = PostProcessingPipeline
        self.adapter_type = TorchAdapter

        lengths = (self.windows["end_index"] - self.windows["start_index"]).unique()
        if len(lengths) != 1 or lengths[0] <= 0:
            raise ValueError(f"{dataset_name}: TinyHAR requires fixed-length WHAR windows.")
        args.windowsize = int(lengths[0])
        args.input_length = args.windowsize
        args.whar_channels = self.cfg.selected_channels or self.cfg.available_channels
        args.c_in = len(args.whar_channels)
        args.num_classes = len(self.labels)
        args.sampling_freq = self.cfg.resampling_freq or self.cfg.sampling_freq
        args.exp_mode = self.exp_mode
        args.whar_dataset_id = dataset_name
        args.whar_window_seconds = self.cfg.window_time
        args.whar_window_overlap = self.cfg.window_overlap
        args.whar_normalization = self.cfg.normalization
        args.modality = "whar_" + geometry_key

    def update_train_val_test_keys(self):
        from whar_datasets.utils.loading import open_sample_store

        split = self.splits[self.index_of_cv]
        post = self.post_type(self.cfg, self.pre, self.windows, split.train_indices)
        lock_path = post.samples_dir.with_suffix(".tinyhar.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with _cache_lock(lock_path):
            samples = post.run()
            if samples is None:
                # The per-window disk lookup revalidates the manifest and path on cache misses.
                samples = _MappedSamples(open_sample_store(post.samples_dir))
        loader = self.loader_type(self.activities, self.sessions, self.windows, post.samples_dir, samples)
        training_cfg = self.cfg.model_copy(update={"seed": self.training_seed})
        self.adapter = self.adapter_type(training_cfg, loader, split)
        self.index_of_cv += 1

    def torch_dataset(self, flag):
        split = self.adapter.split
        indices = {"train": split.train_indices, "vali": split.val_indices, "test": split.test_indices}
        return _WindowSubset(self.adapter, indices[flag], self.labels)


def mlphar_token_shape(window_size):
    """Choose near-square token geometry with no padding or discarded samples."""
    tau = isqrt(window_size)
    while window_size % tau:
        tau -= 1
    return window_size // tau, tau
