#!/usr/bin/env python3
import os
import numpy as np
import mne

# === Configuration ===
# List of 16 EEG channel names
CHANNEL_NAMES = [
    'F7', 'F3', 'F4', 'F8',
    'T3', 'C3', 'Cz', 'C4',
    'T4', 'T5', 'P3', 'Pz',
    'P4', 'T6', 'O1', 'O2'
]
# Sampling rate in Hz
SFREQ = 128.0
# Samples per channel per file (1 minute of data)
SAMPLES_PER_CHANNEL = 7680
N_CHANNELS = len(CHANNEL_NAMES)

# Path to the folder containing the LMSU .txt files
FOLDER_PATH = "sch"


def convert_txt_to_edf(txt_path, edf_path):
    """Load a TXT file, convert to MNE RawArray, and export as EDF."""
    # Load the single-column EEG data
    data = np.loadtxt(txt_path)
    expected = N_CHANNELS * SAMPLES_PER_CHANNEL
    if data.size != expected:
        raise ValueError(
            f"File {txt_path!r} has {data.size} samples; expected {expected}."
        )
    # Reshape to (n_channels, n_samples)
    data = data.reshape(N_CHANNELS, SAMPLES_PER_CHANNEL)

    # Create MNE info structure
    info = mne.create_info(
        ch_names=CHANNEL_NAMES,
        sfreq=SFREQ,
        ch_types=['eeg'] * N_CHANNELS
    )
    # Build RawArray
    raw = mne.io.RawArray(data, info)

    # Export to EDF
    mne.export.export_raw(
        edf_path,
        raw,
        fmt='edf',
        physical_range='auto',
        overwrite=True,
        add_ch_type=True
    )


def main():
    """Iterate through .txt files in the folder and convert each to EDF."""
    for fname in os.listdir(FOLDER_PATH):
        if not fname.lower().endswith('.eea'):
            continue
        txt_path = os.path.join(FOLDER_PATH, fname)
        base, _ = os.path.splitext(fname)
        edf_name = f"s{base}.edf"
        edf_path = os.path.join(FOLDER_PATH, edf_name)

        print(f"Converting {fname} → {edf_name}")
        convert_txt_to_edf(txt_path, edf_path)


if __name__ == '__main__':
    main()
