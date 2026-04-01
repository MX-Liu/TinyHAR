import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from scipy.signal import butter, filtfilt, welch
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from typing import List, Dict, Any, Tuple, Optional

# Small constant for numerical stability
EPSILON = 1e-10

# ---------- Noise Evaluation Utilities ----------

def low_pass_filter(data: np.ndarray, cutoff: float = 5.0, fs: float = 50.0, order: int = 4) -> np.ndarray:
    """
    Applies a low-pass Butterworth filter to the data using zero-phase filtering.

    Args:
        data (np.ndarray): 1D array containing the signal data.
        cutoff (float): The cutoff frequency of the filter in Hz.
        fs (float): The sampling frequency of the signal in Hz.
        order (int): The order of the Butterworth filter.

    Returns:
        np.ndarray: The filtered data.
    """
    if len(data) <= order * 3: # filtfilt requirement
        warnings.warn(f"Signal length ({len(data)}) too short for filter order ({order}). Skipping filtering.", UserWarning)
        return data.copy() # Return original data if too short
    nyq = 0.5 * fs
    if cutoff >= nyq:
        warnings.warn(f"Filter cutoff frequency ({cutoff} Hz) is >= Nyquist frequency ({nyq} Hz). Skipping filtering.", UserWarning)
        return data.copy() # Return original if cutoff is too high

    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    try:
        filtered_data = filtfilt(b, a, data)
        return filtered_data
    except ValueError as e:
         warnings.warn(f"Could not apply filter: {e}. Returning original data.", UserWarning)
         return data.copy()


def compute_snr(raw: np.ndarray, filtered: np.ndarray) -> float:
    """
    Computes the Signal-to-Noise Ratio (SNR) in decibels (dB).

    Assumes 'signal' is the low-frequency component (filtered data)
    and 'noise' is the high-frequency component (raw - filtered).
    SNR = 10 * log10( Power(filtered) / Power(noise) )

    Args:
        raw (np.ndarray): The original 1D signal data.
        filtered (np.ndarray): The low-pass filtered version of the signal data.

    Returns:
        float: SNR value in dB. Returns inf if noise power is zero and signal power is non-zero.
               Returns NaN if both signal and noise power are zero.
               Returns a very small number if signal power is zero and noise power is non-zero.
    """
    noise = raw - filtered
    signal_power = np.mean(filtered ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power < EPSILON:
        if signal_power < EPSILON:
            return np.nan  # Undefined (0/0)
        else:
            return np.inf  # Perfect signal reconstruction (infinite SNR)
    elif signal_power < EPSILON:
         # Noise exists, but signal is zero. Very low SNR.
         # 10*log10(epsilon/noise_power) will be very negative.
         return 10 * np.log10(EPSILON / noise_power)

    snr_value = signal_power / noise_power
    return 10 * np.log10(snr_value)


def spectral_entropy(signal: np.ndarray, fs: float = 50.0, nperseg: Optional[int] = None) -> float:
    """
    Calculates the Spectral Entropy of a signal channel using Welch's method for PSD.

    Uses base 2 logarithm, result is in 'bits'. Higher values indicate a
    flatter, more noise-like spectrum.

    Args:
        signal (np.ndarray): 1D array containing the signal data.
        fs (float): The sampling frequency in Hz.
        nperseg (Optional[int]): Length of each segment for Welch's method.
                                 If None, defaults to min(256, len(signal)).

    Returns:
        float: Spectral Entropy value in bits. Returns NaN if signal power is zero.
    """
    if nperseg is None:
        nperseg = min(len(signal), 256)

    # Ensure nperseg is not larger than signal length
    nperseg = min(nperseg, len(signal))
    if nperseg == 0:
        return np.nan # Cannot compute PSD with zero length segment

    try:
        freqs, psd = welch(signal, fs=fs, nperseg=nperseg, scaling='density')
    except ValueError as e:
        warnings.warn(f"Could not compute Welch PSD: {e}. Returning NaN for Spectral Entropy.", UserWarning)
        return np.nan


    psd_sum = np.sum(psd)
    if psd_sum < EPSILON:
        warnings.warn("Total power in signal is near zero. Spectral Entropy is undefined. Returning NaN.", UserWarning)
        return np.nan  # Undefined if total power is zero

    psd_norm = psd / psd_sum
    # Use base=2 for bits, add epsilon for stability if psd_norm values are 0
    return entropy(psd_norm + EPSILON, base=2)


def total_variation(signal: np.ndarray) -> float:
    """
    Calculates the Total Variation of a signal channel.

    Sum of the absolute differences between consecutive samples. Measures jitter.

    Args:
        signal (np.ndarray): 1D array containing the signal data.

    Returns:
        float: Total Variation value. Returns 0 if signal length < 2.
    """
    if len(signal) < 2:
        return 0.0
    return np.sum(np.abs(np.diff(signal)))


# ---------- Main Evaluation Function ----------
def evaluate_noise(
    dataloader: DataLoader,
    dataset_name: str = "",
    fs: float = 50.0,
    filter_cutoff: float = 5.0,
    filter_order: int = 4,
    welch_nperseg: Optional[int] = None,
    sample_limit: Optional[int] = 100
) -> pd.DataFrame:
    """
    Evaluates noise metrics (SNR, Spectral Entropy, Total Variation) for samples
    from a PyTorch DataLoader.

    Args:
        dataloader (DataLoader): DataLoader yielding batches of data. Assumes
                                 the first element of the batch tuple is the
                                 signal tensor with shape [batch, time, channels].
        dataset_name (str): Name of the dataset for labeling results.
        fs (float): Sampling frequency in Hz.
        filter_cutoff (float): Cutoff frequency for the low-pass filter used in SNR calc.
        filter_order (int): Order for the low-pass filter used in SNR calc.
        welch_nperseg (Optional[int]): Segment length for Welch PSD calculation in spectral entropy.
                                       Defaults to min(256, signal_length).
        sample_limit (Optional[int]): Maximum number of samples to process. If None, process all.

    Returns:
        pd.DataFrame: DataFrame containing the calculated metrics for each channel
                      of each processed sample.
    """
    results: List[Dict[str, Any]] = []
    samples_processed = 0

    for batch_idx, batch_data in enumerate(dataloader):
        # Assuming data is the first element in the batch tuple/list
        # Handle potential tuples/lists from dataloader
        if isinstance(batch_data, (list, tuple)):
            sample_x = batch_data[0]
        else:
            sample_x = batch_data

        # Ensure it's a tensor and move to CPU for numpy conversion
        if not isinstance(sample_x, torch.Tensor):
            warnings.warn(f"Batch {batch_idx}: Expected torch.Tensor, got {type(sample_x)}. Skipping batch.", UserWarning)
            continue

        data_batch = sample_x.cpu().numpy()

        # Expected shape: [batch_size, time, channels]
        if data_batch.ndim != 3:
            warnings.warn(f"Batch {batch_idx}: Expected data shape [batch, time, channels], got {data_batch.shape}. Skipping batch.", UserWarning)
            continue

        batch_size, seq_len, num_channels = data_batch.shape

        if seq_len < 2:
             warnings.warn(f"Batch {batch_idx}: Sequence length ({seq_len}) < 2. Skipping batch.", UserWarning)
             continue

        for i in range(batch_size):
            if sample_limit is not None and samples_processed >= sample_limit:
                break

            current_sample_data = data_batch[i] # Shape [time, channels]

            for ch in range(num_channels):
                raw = current_sample_data[:, ch]

                # Calculate metrics
                filtered = low_pass_filter(raw, cutoff=filter_cutoff, fs=fs, order=filter_order)
                snr_val = compute_snr(raw, filtered)
                entropy_val = spectral_entropy(raw, fs=fs, nperseg=welch_nperseg)
                tv = total_variation(raw)

                results.append({
                    'dataset': dataset_name,
                    'batch_idx': batch_idx,
                    'sample_in_batch': i,
                    'channel': ch,
                    'snr_db': snr_val,
                    'spectral_entropy_bits': entropy_val, # Renamed for clarity
                    'total_variation': tv
                })
            samples_processed += 1

        if sample_limit is not None and samples_processed >= sample_limit:
            print(f"Reached sample limit ({sample_limit}). Stopping.")
            break

    if not results:
         warnings.warn("No results generated. Check data format and sample limit.", UserWarning)
         # Return empty DataFrame with expected columns
         return pd.DataFrame(columns=['dataset', 'batch_idx', 'sample_in_batch', 'channel',
                                       'snr_db', 'spectral_entropy_bits', 'total_variation'])

    return pd.DataFrame(results)

# ---------- Visualization ----------
def plot_noise_metrics(df: pd.DataFrame):
    """
    Generates boxplots comparing noise metrics across datasets.

    Args:
        df (pd.DataFrame): DataFrame generated by evaluate_noise, potentially
                           concatenated from multiple datasets.
    """
    if df.empty:
        print("DataFrame is empty, cannot generate plot.")
        return

    # Use the possibly renamed spectral entropy column
    value_vars = ['snr_db', 'spectral_entropy_bits', 'total_variation']
    # Ensure all columns exist before melting
    value_vars = [col for col in value_vars if col in df.columns]
    if not value_vars:
        print("Metric columns not found in DataFrame, cannot generate plot.")
        return

    id_vars = ['dataset', 'channel']
    if 'channel' not in df.columns:
         id_vars = ['dataset'] # Adapt if channel info isn't needed/present

    melted = df.melt(id_vars=id_vars,
                     value_vars=value_vars,
                     var_name='metric', value_name='value')

    plt.figure(figsize=(15, 7)) # Adjusted size
    sns.boxplot(data=melted, x='metric', y='value', hue='dataset', showfliers=False) # Turned off outliers for potential clarity
    plt.title("Noise Metrics Comparison Across Datasets (Median and Quartiles)", fontsize=14)
    plt.ylabel("Metric Value", fontsize=12)
    plt.xlabel("Metric", fontsize=12)
    plt.xticks(rotation=10) # Slight rotation if metric names are long
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.legend(title='Dataset', bbox_to_anchor=(1.02, 1), loc='upper left') # Move legend outside
    plt.tight_layout(rect=[0, 0, 0.9, 1]) # Adjust layout for legend
    plt.show()

# ---------- Example Integration ----------

class DummyIMUDataset(Dataset):
    """Generates dummy IMU-like data for testing."""
    def __init__(self, n_samples: int = 50, seq_len: int = 200, n_channels: int = 6, fs: float = 50.0, noise_level: float = 0.1):
        self.n_samples = n_samples
        self.seq_len = seq_len
        self.n_channels = n_channels
        self.fs = fs
        self.noise_level = noise_level
        self.samples = self._generate_data()

    def _generate_data(self) -> List[torch.Tensor]:
        samples_list = []
        time = np.linspace(0, self.seq_len / self.fs, self.seq_len, endpoint=False)
        for _ in range(self.n_samples):
            channels = []
            for i in range(self.n_channels):
                # Add some varying signal components (sine waves, maybe a trend)
                freq1 = np.random.uniform(0.5, 5) # Random low frequency
                amp1 = np.random.uniform(0.2, 1.0)
                signal = amp1 * np.sin(2 * np.pi * freq1 * time)

                # Add another component sometimes
                if np.random.rand() > 0.5:
                    freq2 = np.random.uniform(5, self.fs / 4) # Higher frequency
                    amp2 = np.random.uniform(0.1, 0.5)
                    signal += amp2 * np.sin(2 * np.pi * freq2 * time)

                # Add DC offset / bias drift (slow sine)
                bias = np.random.uniform(-0.2, 0.2) + 0.1 * np.sin(2*np.pi * 0.1 * time + np.random.rand()*np.pi)

                # Add noise
                noise = np.random.normal(0, self.noise_level * (i+1)/self.n_channels, self.seq_len) # Vary noise per channel

                channels.append(signal + bias + noise)

            # Stack channels and convert to tensor -> shape [time, channels]
            sample_np = np.stack(channels, axis=1).astype(np.float32)
            samples_list.append(torch.from_numpy(sample_np))
        return samples_list

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        # Return data, dummy label, dummy subject_id
        return self.samples[idx], 0, 0

# --- Simulation ---
if __name__ == "__main__":
    FS = 50.0  # Sampling Frequency shared across datasets
    BATCH_SIZE = 4 # Use a batch size > 1 to test handling
    SAMPLE_LIMIT = 50 # Process fewer samples for a quick run

    # Simulate for two datasets with potentially different noise characteristics
    all_results = []

    # Dataset 1: Lower noise
    print("Generating Dataset 'LowNoiseDataset'...")
    ds1 = DummyIMUDataset(n_samples=60, n_channels=6, fs=FS, noise_level=0.05)
    loader1 = DataLoader(ds1, batch_size=BATCH_SIZE)
    print("Evaluating 'LowNoiseDataset'...")
    df_noise1 = evaluate_noise(loader1, "LowNoiseDataset", fs=FS, sample_limit=SAMPLE_LIMIT, filter_cutoff=10.0) # Example: higher cutoff
    all_results.append(df_noise1)
    print(f"Finished 'LowNoiseDataset'. Processed {len(df_noise1['batch_idx'].unique()) * BATCH_SIZE if not df_noise1.empty else 0} potential samples.")


    # Dataset 2: Higher noise
    print("\nGenerating Dataset 'HighNoiseDataset'...")
    ds2 = DummyIMUDataset(n_samples=60, n_channels=6, fs=FS, noise_level=0.25)
    loader2 = DataLoader(ds2, batch_size=BATCH_SIZE)
    print("Evaluating 'HighNoiseDataset'...")
    df_noise2 = evaluate_noise(loader2, "HighNoiseDataset", fs=FS, sample_limit=SAMPLE_LIMIT, filter_cutoff=5.0) # Example: lower cutoff
    all_results.append(df_noise2)
    print(f"Finished 'HighNoiseDataset'. Processed {len(df_noise2['batch_idx'].unique()) * BATCH_SIZE if not df_noise2.empty else 0} potential samples.")


    # Combine and visualize
    if all_results and any(not df.empty for df in all_results):
        print("\nCombining results and plotting...")
        df_all = pd.concat([df for df in all_results if not df.empty], ignore_index=True)

        # Display head of the combined dataframe
        print("\n--- Combined Results Head ---")
        print(df_all.head())

        # Display basic statistics
        print("\n--- Basic Statistics (Grouped by Dataset & Metric) ---")
        print(df_all.groupby(['dataset', 'metric'])['value'].describe() if 'metric' in df_all.columns else "Metrics column not found")


        plot_noise_metrics(df_all)
    else:
        print("\nNo results were generated to plot.")