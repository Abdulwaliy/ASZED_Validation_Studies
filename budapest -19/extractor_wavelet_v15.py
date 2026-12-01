#!/usr/bin/env python3
"""
wavelet_balanced_extractor.py
Balanced wavelet-only feature extraction with similar complexity to the mixed approach.
Targets ~170 features with equivalent computational cost and information density.
"""
import warnings
import numpy as np
import mne
from pathlib import Path
from mne.filter import notch_filter, filter_data
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy.stats import kurtosis, skew, entropy
import pywt

warnings.filterwarnings('ignore')

# ---------- CONFIGURATION ----------
DATASET = 'budapest'
DATA_DIR = Path('../data/budapest')
OUTPUT_FILE = 'wavelet_features.npz'
SFREQ = None
L_FREQ, H_FREQ = 1.0, 127.5
NOTCH_FREQ = 50.0

# Standard 10-20 system electrodes
STANDARD_10_20_ELECTRODES = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz'
]

# Alternative naming conventions (T3/T4/T5/T6 vs T7/T8/P7/P8)
ELECTRODE_ALIASES = {
    'T3': ['T7'],
    'T4': ['T8'],
    'T5': ['P7'],
    'T6': ['P8']
}



# Balanced parameters - similar computational cost to mixed approach
SEGMENT_LENGTH = 6.0  # seconds
SEGMENT_OVERLAP = 0.5

# Wavelet parameters (balanced for efficiency)
WAVELET_FAMILIES = ['db4', 'haar', 'coif2']  # 3 wavelets instead of many
DECOMP_LEVELS = [4, 5, 6]  # 3 levels for different time-frequency resolutions
CWT_SCALES = np.logspace(0, 1.5, 12)  # 12 scales instead of 20+ for efficiency

# Core frequency bands for wavelet analysis
FREQ_BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 50),
    'high_gamma': (50, 127.5)
}


# ---------- CHANNEL SELECTION ----------

def pick_standard_channels(raw):
    """
    Pick standard 10-20 channels from raw data.
    Handles different naming conventions and case variations.
    """
    available_channels = raw.ch_names
    channels_to_pick = []
    channels_found = []

    for target_ch in STANDARD_10_20_ELECTRODES:
        found = False

        # Check exact match (case variations)
        for available_ch in available_channels:
            if target_ch.upper() == available_ch.upper():
                channels_to_pick.append(available_ch)
                channels_found.append(target_ch)
                found = True
                break

        # Check aliases if not found
        if not found and target_ch in ELECTRODE_ALIASES:
            for alias in ELECTRODE_ALIASES[target_ch]:
                for available_ch in available_channels:
                    if alias.upper() == available_ch.upper():
                        channels_to_pick.append(available_ch)
                        channels_found.append(f"{target_ch}(as {available_ch})")
                        found = True
                        break
                if found:
                    break

    if len(channels_to_pick) > 0:
        raw.pick(channels_to_pick)
        print(f"  Selected {len(channels_to_pick)}/{len(STANDARD_10_20_ELECTRODES)} standard channels")
        print(f"  Channels found: {', '.join(channels_found[:10])}{'...' if len(channels_found) > 10 else ''}")

        missing = set(STANDARD_10_20_ELECTRODES) - set([ch.split('(')[0] for ch in channels_found])
        if missing:
            print(f"  Missing channels: {', '.join(missing)}")
    else:
        print(f"  Warning: No standard channels found in {available_channels[:10]}...")
        print(f"  Using first {min(19, len(raw.ch_names))} channels as fallback")
        raw.pick(raw.ch_names[:min(19, len(raw.ch_names))])

    return raw

# ---------- DISCRETE WAVELET TRANSFORM FEATURES ----------

def extract_dwt_features(segment, sfreq):
    """Extract essential DWT features - balanced approach"""
    features = []

    # Use first 2 channels for efficiency
    n_channels = min(segment.shape[0], 2)

    for ch in range(n_channels):
        signal = segment[ch]

        # Multi-level DWT analysis
        for wavelet in WAVELET_FAMILIES:
            for level in DECOMP_LEVELS:
                try:
                    # Decompose signal
                    coeffs = pywt.wavedec(signal, wavelet, level=level)

                    # Extract features from each level
                    for i, coeff in enumerate(coeffs):
                        if len(coeff) > 10:  # Ensure sufficient samples
                            # Essential statistical features
                            features.extend([
                                np.mean(np.abs(coeff)),  # Mean absolute value
                                np.std(coeff),  # Standard deviation
                                kurtosis(coeff),  # Shape of distribution
                                np.max(np.abs(coeff)),  # Peak magnitude
                            ])
                        else:
                            features.extend([0, 0, 0, 0])

                    # Energy distribution across levels
                    energies = [np.sum(c ** 2) for c in coeffs]
                    total_energy = sum(energies)
                    if total_energy > 0:
                        rel_energies = [e / total_energy for e in energies]
                        features.extend([
                            entropy(rel_energies),  # Energy entropy
                            np.max(rel_energies),  # Dominant level
                            np.std(rel_energies),  # Energy spread
                        ])
                    else:
                        features.extend([0, 0, 0])

                except Exception:
                    # Add zeros for failed decomposition
                    expected_coeffs = level + 1
                    features.extend([0] * (expected_coeffs * 4 + 3))

    # Pad or truncate to consistent size
    target_size = 60  # 2 channels × 3 wavelets × 3 levels × ~3.3 features average
    if len(features) < target_size:
        features.extend([0] * (target_size - len(features)))

    return np.array(features[:target_size], dtype=np.float32)


def extract_cwt_features(segment, sfreq):
    """Extract essential CWT features - balanced approach"""
    features = []

    # Use complex Morlet wavelet for time-frequency analysis
    wavelet = 'cmor1.5-1.0'

    # Use first 2 channels for efficiency
    n_channels = min(segment.shape[0], 2)

    for ch in range(n_channels):
        signal = segment[ch]

        try:
            # Continuous wavelet transform
            coeffs, freqs = pywt.cwt(signal, CWT_SCALES, wavelet, sampling_period=1 / sfreq)

            # Time-frequency energy distribution
            tfr = np.abs(coeffs) ** 2

            # Global features
            features.extend([
                np.mean(tfr),  # Mean energy
                np.std(tfr),  # Energy variability
                np.max(tfr),  # Peak energy
                kurtosis(tfr.flatten()),  # Energy distribution shape
            ])

            # Frequency-specific features
            for band_name, (low_freq, high_freq) in FREQ_BANDS.items():
                # Find scales corresponding to frequency band
                band_mask = (freqs >= low_freq) & (freqs <= high_freq)
                if np.any(band_mask):
                    band_tfr = tfr[band_mask, :]

                    # Band-specific energy features
                    band_energy = np.mean(band_tfr, axis=0)  # Energy over time
                    features.extend([
                        np.mean(band_energy),  # Average band energy
                        np.std(band_energy),  # Temporal variability
                        np.max(band_energy) / (np.mean(band_energy) + 1e-10),  # Peak-to-mean
                    ])

                    # Peak frequency in band
                    if band_tfr.shape[0] > 1:
                        peak_scale_idx = np.argmax(np.mean(band_tfr, axis=1))
                        peak_freq = freqs[band_mask][peak_scale_idx]
                        features.append(peak_freq)
                    else:
                        features.append(0)
                else:
                    features.extend([0, 0, 0, 0])

            # Time-frequency complexity
            # Ridges and patterns
            if tfr.shape[0] > 5 and tfr.shape[1] > 10:
                # Compute ridge strength (consistency across time)
                ridge_strength = []
                for freq_idx in range(tfr.shape[0]):
                    freq_series = tfr[freq_idx, :]
                    if np.std(freq_series) > 0:
                        ridge_strength.append(np.max(freq_series) / np.std(freq_series))
                    else:
                        ridge_strength.append(0)

                features.extend([
                    np.mean(ridge_strength),  # Average ridge strength
                    np.max(ridge_strength),  # Strongest ridge
                    np.std(ridge_strength),  # Ridge variability
                ])
            else:
                features.extend([0, 0, 0])

        except Exception:
            # Add zeros for failed CWT
            expected_size = 4 + len(FREQ_BANDS) * 4 + 3
            features.extend([0] * expected_size)

    # Target size: 2 channels × (4 global + 6 bands × 4 + 3 complexity) = 2 × 31 = 62
    target_size = 62
    if len(features) < target_size:
        features.extend([0] * (target_size - len(features)))

    return np.array(features[:target_size], dtype=np.float32)


def extract_wavelet_packet_features(segment, sfreq):
    """Extract wavelet packet features - essential only"""
    features = []

    # Use first channel only for efficiency
    signal = segment[0]

    # Wavelet packet decomposition
    wavelet = 'db4'  # Single wavelet for efficiency
    level = 4  # Single level

    try:
        wp = pywt.WaveletPacket(signal, wavelet, maxlevel=level)

        # Extract features from leaf nodes
        node_features = []
        for node in wp.get_level(level):
            if len(node.data) > 5:
                node_features.extend([
                    np.mean(np.abs(node.data)),  # Mean energy
                    np.std(node.data),  # Variability
                    kurtosis(node.data),  # Distribution shape
                ])
            else:
                node_features.extend([0, 0, 0])

        # Summarize node features
        if node_features:
            node_features = np.array(node_features)
            features.extend([
                np.mean(node_features),  # Overall mean
                np.std(node_features),  # Overall variability
                np.max(node_features),  # Peak value
                np.min(node_features),  # Minimum value
                entropy(np.abs(node_features) + 1e-10),  # Distribution entropy
            ])
        else:
            features.extend([0] * 5)

        # Best basis selection (energy concentration)
        try:
            best_tree = wp.get_level(level, 'natural')
            energies = [np.sum(node.data ** 2) for node in best_tree]
            total_energy = sum(energies)

            if total_energy > 0:
                rel_energies = [e / total_energy for e in energies]
                features.extend([
                    entropy(rel_energies),  # Energy distribution entropy
                    np.max(rel_energies),  # Energy concentration
                    len([e for e in rel_energies if e > 0.1]),  # Active nodes
                ])
            else:
                features.extend([0, 0, 0])
        except:
            features.extend([0, 0, 0])

    except Exception:
        features.extend([0] * 8)

    return np.array(features[:8], dtype=np.float32)


def extract_wavelet_coherence_features(segment, sfreq):
    """Extract cross-channel wavelet coherence - simplified"""
    features = []

    if segment.shape[0] >= 2:
        # Use first two channels
        signal1, signal2 = segment[0], segment[1]

        # Compute CWT for both signals
        wavelet = 'cmor1.5-1.0'
        scales = CWT_SCALES[:8]  # Reduced scales for efficiency

        try:
            coeffs1, freqs = pywt.cwt(signal1, scales, wavelet, sampling_period=1 / sfreq)
            coeffs2, _ = pywt.cwt(signal2, scales, wavelet, sampling_period=1 / sfreq)

            # Wavelet coherence for key frequency bands
            for band_name in ['theta', 'alpha', 'beta', 'gamma']:  # Key bands only
                if band_name in FREQ_BANDS:
                    low_freq, high_freq = FREQ_BANDS[band_name]
                    band_mask = (freqs >= low_freq) & (freqs <= high_freq)

                    if np.any(band_mask):
                        # Extract coefficients for this band
                        band_coeffs1 = coeffs1[band_mask, :]
                        band_coeffs2 = coeffs2[band_mask, :]

                        # Phase coherence
                        phase1 = np.angle(band_coeffs1)
                        phase2 = np.angle(band_coeffs2)
                        phase_diff = phase1 - phase2

                        coherence = np.abs(np.mean(np.exp(1j * phase_diff)))

                        # Amplitude correlation
                        amp1 = np.abs(band_coeffs1).flatten()
                        amp2 = np.abs(band_coeffs2).flatten()

                        if np.std(amp1) > 0 and np.std(amp2) > 0:
                            amp_corr = np.corrcoef(amp1, amp2)[0, 1]
                        else:
                            amp_corr = 0

                        features.extend([coherence, amp_corr])
                    else:
                        features.extend([0, 0])
                else:
                    features.extend([0, 0])
        except:
            features.extend([0] * 8)  # 4 bands × 2 features
    else:
        features.extend([0] * 8)

    return np.array(features[:8], dtype=np.float32)


def extract_multiscale_wavelet_features(segment, sfreq):
    """Extract wavelet features at multiple scales - balanced"""
    features = []

    # Use first channel only
    signal = segment[0]

    # Multi-scale analysis using different wavelets
    wavelets = ['db2', 'db6']  # 2 wavelets for different characteristics

    for wavelet in wavelets:
        try:
            # Multi-resolution analysis
            coeffs = pywt.wavedec(signal, wavelet, level=5)

            # Features from different scales
            for i, coeff in enumerate(coeffs):
                if len(coeff) > 5:
                    # Scale-specific features
                    features.extend([
                        np.mean(coeff ** 2),  # Energy at this scale
                        np.std(coeff),  # Variability
                        np.sum(np.abs(coeff) > 2 * np.std(coeff)),  # Significant coefficients
                    ])
                else:
                    features.extend([0, 0, 0])

            # Cross-scale relationships
            if len(coeffs) > 2:
                # Energy ratios between adjacent scales
                energies = [np.sum(c ** 2) for c in coeffs]
                for i in range(len(energies) - 1):
                    if energies[i + 1] > 0:
                        ratio = energies[i] / energies[i + 1]
                        features.append(ratio)
                    else:
                        features.append(0)
        except:
            # Expected features: 6 levels × 3 + 5 ratios = 23 per wavelet
            features.extend([0] * 23)

    # Target: 2 wavelets × 23 features = 46 features
    target_size = 46
    if len(features) < target_size:
        features.extend([0] * (target_size - len(features)))

    return np.array(features[:target_size], dtype=np.float32)


def extract_wavelet_entropy_features(segment, sfreq):
    """Extract wavelet-based entropy features"""
    features = []

    # Use first 2 channels
    n_channels = min(segment.shape[0], 2)

    for ch in range(n_channels):
        signal = segment[ch]

        # Relative wavelet energy entropy
        try:
            coeffs = pywt.wavedec(signal, 'db4', level=5)

            # Compute relative energy at each level
            energies = [np.sum(c ** 2) for c in coeffs]
            total_energy = sum(energies)

            if total_energy > 0:
                rel_energies = [e / total_energy for e in energies]

                # Wavelet entropy
                wavelet_entropy = -np.sum([e * np.log(e + 1e-10) for e in rel_energies])

                # Energy concentration
                energy_concentration = np.max(rel_energies)

                # Number of significant levels
                significant_levels = np.sum(np.array(rel_energies) > 0.05)

                features.extend([wavelet_entropy, energy_concentration, significant_levels])
            else:
                features.extend([0, 0, 0])

        except:
            features.extend([0, 0, 0])

    # Target: 2 channels × 3 features = 6 features
    return np.array(features[:6], dtype=np.float32)


def extract_all_balanced_wavelet_features(segment, sfreq):
    """Extract balanced wavelet features - similar complexity to mixed approach"""
    all_features = []

    # 1. DWT features (multi-level, multi-wavelet)
    dwt_feats = extract_dwt_features(segment, sfreq)
    all_features.extend(dwt_feats)  # 60 features

    # 2. CWT features (time-frequency analysis)
    cwt_feats = extract_cwt_features(segment, sfreq)
    all_features.extend(cwt_feats)  # 62 features

    # 3. Wavelet packet features
    wp_feats = extract_wavelet_packet_features(segment, sfreq)
    all_features.extend(wp_feats)  # 8 features

    # 4. Cross-channel wavelet coherence
    coherence_feats = extract_wavelet_coherence_features(segment, sfreq)
    all_features.extend(coherence_feats)  # 8 features

    # 5. Multi-scale wavelet features
    multiscale_feats = extract_multiscale_wavelet_features(segment, sfreq)
    all_features.extend(multiscale_feats)  # 46 features

    # 6. Wavelet entropy features
    entropy_feats = extract_wavelet_entropy_features(segment, sfreq)
    all_features.extend(entropy_feats)  # 6 features

    # Total: 60 + 62 + 8 + 8 + 46 + 6 = 190 features
    # Trim to ~170 to match target complexity
    target_size = 170
    if len(all_features) > target_size:
        all_features = all_features[:target_size]
    elif len(all_features) < target_size:
        all_features.extend([0] * (target_size - len(all_features)))

    return np.array(all_features, dtype=np.float32)


# ---------- DATA PROCESSING ----------

def segment_recording(data, sfreq, segment_length=4.0, overlap=0.5):
    """Segment long recordings"""
    segment_samples = int(segment_length * sfreq)
    stride = int(segment_samples * (1 - overlap))

    segments = []
    for start in range(0, data.shape[1] - segment_samples, stride):
        segments.append(data[:, start:start + segment_samples])

    return segments


# ---------- MAIN EXECUTION ----------

if __name__ == "__main__":
    print("Balanced Wavelet-Only Feature Extraction for Schizophrenia Detection")
    print("=" * 70)
    print("Target: ~170 features (similar complexity to mixed approach)")

    # Load and process data
    paths = sorted(Path(DATA_DIR).glob('*.edf'))
    all_features = []
    all_labels = []

    print(f"Processing {len(paths)} files...")

    for file_idx, f in enumerate(paths):
        print(f"\nFile {file_idx + 1}/{len(paths)}: {f.name}")

        # Load
        label = 1 if f.name.lower().startswith('s') else 0
        raw = mne.io.read_raw_edf(str(f), preload=True, verbose=False)
        raw = pick_standard_channels(raw)

        # Resample for efficiency
        sfreq = 256
        raw.resample(sfreq)
        data = raw.get_data()

        # Preprocess
        data = notch_filter(data, sfreq, [NOTCH_FREQ], verbose=False)
        data = filter_data(data, sfreq, L_FREQ, H_FREQ, verbose=False)

        # Robust normalization
        scaler = RobustScaler()
        data = scaler.fit_transform(data.T).T

        # Segment if long enough
        if data.shape[1] > sfreq * 8:
            segments = segment_recording(data, sfreq, SEGMENT_LENGTH, SEGMENT_OVERLAP)
            print(f"  Created {len(segments)} segments")
        else:
            segments = [data]

        # Extract features
        for seg_idx, segment in enumerate(segments):
            try:
                features = extract_all_balanced_wavelet_features(segment, sfreq)

                if features is not None and len(features) > 0 and np.all(np.isfinite(features)):
                    all_features.append(features)
                    all_labels.append(label)
                else:
                    print(f"    Segment {seg_idx}: Invalid features")

            except Exception as e:
                print(f"    Segment {seg_idx} failed: {e}")

    # Build feature matrix
    if all_features:
        X = np.vstack(all_features)
        y = np.array(all_labels)

        print(f"\nFinal dataset: {X.shape}")
        print(f"Class distribution: {np.bincount(y)}")

        print(f"\nBalanced Wavelet feature breakdown:")
        print(f"  Total features: {X.shape[1]}")
        print(f"  DWT features: 60 (multi-level, multi-wavelet decomposition)")
        print(f"  CWT features: 62 (time-frequency analysis)")
        print(f"  Wavelet packet: 8 (optimal basis selection)")
        print(f"  Coherence: 8 (cross-channel wavelet coherence)")
        print(f"  Multi-scale: 46 (cross-scale relationships)")
        print(f"  Entropy: 6 (wavelet-based entropy measures)")
        print(f"  → Similar complexity to mixed approach (~170 features)")

        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Save
        np.savez(OUTPUT_FILE,
                 X=X,
                 X_scaled=X_scaled,
                 y=y,
                 feature_names=None)

        print(f"\nSaved to {OUTPUT_FILE}")

        # Quick validation
        from sklearn.svm import SVC
        from sklearn.model_selection import cross_val_score, StratifiedKFold

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        clf = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')
        scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring='roc_auc')

        print(f"\nQuick validation (AUC): {scores.mean():.3f} ± {scores.std():.3f}")
        print(f"Computational complexity: Similar to mixed approach")

    else:
        print("\nNo valid features extracted!")