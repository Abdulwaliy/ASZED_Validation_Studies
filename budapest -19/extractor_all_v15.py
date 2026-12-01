#!/usr/bin/env python3
"""
enhanced_koopman_extractor.py
Enhanced Koopman feature extraction with richer time-frequency representations.
Incorporates insights from SchizoNET paper for improved schizophrenia detection.
"""
import warnings
import numpy as np
import mne
from pathlib import Path
from mne.filter import notch_filter, filter_data
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy.signal import hilbert, coherence, welch
from scipy.stats import kurtosis, skew
import pywt



# changed
#    6 seconds, 100 Hz components
#
#

warnings.filterwarnings('ignore')

# Import Koopman libraries
try:
    from pydmd import DMD, HODMD, BOPDMD, FbDMD, MrDMD, SpDMD

    HAS_PYDMD = True
except ImportError:
    HAS_PYDMD = False
    print("ERROR: PyDMD not found. Install with: pip install pydmd")

try:
    import pykoopman as pk

    HAS_PYKOOPMAN = True
    print("pykoopman available")
except ImportError:
    HAS_PYKOOPMAN = False
    print("Warning: pykoopman not found. Install with: pip install pykoopman")

if not HAS_PYDMD and not HAS_PYKOOPMAN:
    raise ImportError("At least one Koopman library (PyDMD or pykoopman) must be installed!")

# ---------- CONFIGURATION ----------
DATASET = 'budapest'
DATA_DIR = Path('../data/budapest')
OUTPUT_FILE = 'all_features.npz'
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

# Enhanced parameters
SEGMENT_LENGTH = 8.0  # seconds
SEGMENT_OVERLAP = 0.5
MAX_DELAY = 30
DMD_RANK = 5

# Feature selection
USE_PYDMD = HAS_PYDMD
USE_PYKOOPMAN = HAS_PYKOOPMAN
USE_MULTIPLE_DELAYS = True
USE_BAND_SPECIFIC = True
USE_TIME_FREQUENCY = True  # New: time-frequency features
USE_WAVELET_FEATURES = True  # New: wavelet-based features

# Extended frequency bands with focus on gamma
FREQ_BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'low_gamma': (30, 50),  # Split gamma for finer resolution
    'high_gamma': (50, 127.5)  # Extended gamma range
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

# ---------- ENHANCED PYDMD FEATURES ----------

def extract_enhanced_pydmd_features(segment, sfreq, delay=20):
    """Extract enhanced PyDMD features with focus on phase and stability"""
    features = []

    # Create delay embedding
    n_embed = segment.shape[1] - delay
    if n_embed < 100:
        return None

    # Create Hankel matrix with overlapping windows
    X = []
    for i in range(0, delay, 3):  # More overlap for richer representation
        X.append(segment[:, i:i + n_embed])
    X = np.vstack(X)

    # 1. Standard DMD with enhanced features
    try:
        dmd = DMD(svd_rank=DMD_RANK, exact=True)
        dmd.fit(X)

        eigs = np.array(dmd.eigs, dtype=complex)
        amps = np.abs(dmd.amplitudes)
        modes = dmd.modes

        # Enhanced eigenvalue features
        eig_mags = np.abs(eigs)
        features.extend([
            np.mean(eig_mags),
            np.std(eig_mags),
            np.max(eig_mags),
            np.min(eig_mags),
            kurtosis(eig_mags),  # Shape of distribution
            skew(eig_mags),  # Asymmetry
            np.sum(eig_mags > 0.95),  # Near unit circle
            np.sum(eig_mags < 0.5),  # Near origin
            np.sum((eig_mags > 0.8) & (eig_mags < 1.2)),  # Stable region
        ])

        # Enhanced phase features
        phases = np.angle(eigs)
        phase_coherence = np.abs(np.mean(np.exp(1j * phases)))
        phase_entropy = -np.sum(np.abs(phases) * np.log(np.abs(phases) + 1e-10))

        features.extend([
            phase_coherence,
            np.std(phases),
            phase_entropy,
            np.max(np.diff(sorted(phases))),  # Max phase gap
        ])

        # Mode features
        if modes.shape[0] > 0:
            mode_energies = np.sum(np.abs(modes) ** 2, axis=0)
            features.extend([
                np.std(mode_energies),
                kurtosis(mode_energies),
                mode_energies[0] / (np.sum(mode_energies) + 1e-10),  # Dominant mode ratio
            ])
        else:
            features.extend([0, 0, 0])

    except Exception as e:
        print(f"    Enhanced DMD failed: {e}")
        features.extend([0] * 16)

    # 2. Time-resolved DMD (sliding window)
    try:
        window_size = n_embed // 3
        stride = window_size // 2
        time_eigs = []

        for start in range(0, n_embed - window_size, stride):
            X_window = X[:, start:start + window_size]
            dmd_window = DMD(svd_rank=3, exact=True)
            dmd_window.fit(X_window)
            time_eigs.append(np.abs(dmd_window.eigs))

        # Temporal stability features
        if len(time_eigs) > 1:
            time_eigs = np.array(time_eigs)
            features.extend([
                np.mean(np.std(time_eigs, axis=0)),  # Eigenvalue stability
                np.max(np.diff(np.mean(time_eigs, axis=1))),  # Max change
            ])
        else:
            features.extend([0, 0])

    except:
        features.extend([0, 0])

    return np.array(features, dtype=np.float32)


# ---------- TIME-FREQUENCY FEATURES ----------

def extract_time_frequency_features(segment, sfreq):
    """Extract time-frequency features inspired by SchizoNET"""
    features = []

    for band_name, (low, high) in FREQ_BANDS.items():
        band_data = filter_data(segment, sfreq, low, high, verbose=False)

        # Instantaneous amplitude and phase
        analytic = hilbert(band_data, axis=1)
        inst_amplitude = np.abs(analytic)
        inst_phase = np.angle(analytic)

        # Amplitude features
        features.extend([
            np.mean(inst_amplitude),
            np.std(inst_amplitude),
            kurtosis(inst_amplitude.flatten()),
        ])

        # Phase features
        phase_diff = np.diff(inst_phase, axis=1)
        inst_freq = np.abs(phase_diff) / (2 * np.pi / sfreq)

        features.extend([
            np.mean(inst_freq),
            np.std(inst_freq),
        ])

        # Inter-channel synchrony (critical for schizophrenia)
        if segment.shape[0] >= 2:
            # Phase locking value
            phase_diff_channels = inst_phase[0] - inst_phase[1]
            plv = np.abs(np.mean(np.exp(1j * phase_diff_channels)))
            features.append(plv)

            # Amplitude correlation
            amp_corr = np.corrcoef(inst_amplitude[0], inst_amplitude[1])[0, 1]
            features.append(amp_corr)
        else:
            features.extend([0, 0])

    return np.array(features, dtype=np.float32)


# ---------- WAVELET KOOPMAN FEATURES ----------

def extract_wavelet_koopman_features(segment, sfreq):
    """Combine wavelet decomposition with Koopman analysis"""
    features = []

    # Use Morlet wavelet for time-frequency analysis
    wavelet = 'cmor1.5-1.0'
    scales = np.logspace(0, 2, 20)  # Frequency scales

    for ch_idx in range(min(2, segment.shape[0])):  # First two channels
        # Continuous wavelet transform
        coeffs, freqs = pywt.cwt(segment[ch_idx], scales, wavelet, sampling_period=1 / sfreq)

        # Apply DMD to wavelet coefficients
        try:
            # Select most energetic scales
            energy = np.sum(np.abs(coeffs) ** 2, axis=1)
            top_scales = np.argsort(energy)[-5:]  # Top 5 scales

            for scale_idx in top_scales:
                scale_data = coeffs[scale_idx].reshape(1, -1)

                # Quick DMD on wavelet scale
                if scale_data.shape[1] > 100:
                    dmd = DMD(svd_rank=2, exact=True)
                    dmd.fit(scale_data.T)

                    eigs = np.abs(dmd.eigs)
                    features.extend([
                        np.mean(eigs),
                        np.max(eigs) - np.min(eigs),
                    ])
                else:
                    features.extend([0, 0])

        except:
            features.extend([0] * 10)  # 5 scales × 2 features

    return np.array(features, dtype=np.float32)


# ---------- ENHANCED BAND-SPECIFIC DMD ----------

def extract_enhanced_band_dmd(segment, sfreq):
    """Enhanced band-specific DMD with cross-frequency coupling"""
    features = []

    band_data = {}
    for band_name, (low, high) in FREQ_BANDS.items():
        band_data[band_name] = filter_data(segment, sfreq, low, high, verbose=False)

    # Within-band features
    for band_name, data in band_data.items():
        try:
            delay = 10
            n_embed = data.shape[1] - delay
            if n_embed < 50:
                features.extend([0, 0, 0, 0])
                continue

            X_band = np.vstack([data[:, i:i + n_embed] for i in range(0, delay, 5)])

            # Use SpDMD for sparse representation
            dmd = SpDMD(svd_rank=3, gamma=1.0) if 'gamma' in band_name else DMD(svd_rank=3, exact=True)
            dmd.fit(X_band)

            eigs = np.array(dmd.eigs, dtype=complex)

            features.extend([
                np.mean(np.abs(eigs)),
                np.std(np.abs(eigs)),
                np.mean(np.angle(eigs)),
                np.std(np.angle(eigs)),
            ])

        except:
            features.extend([0, 0, 0, 0])

    # Cross-frequency coupling (important for schizophrenia)
    try:
        # Phase-amplitude coupling between theta and gamma
        theta_phase = np.angle(hilbert(band_data['theta'][0]))
        gamma_amp = np.abs(hilbert(band_data['low_gamma'][0]))

        # Modulation index
        n_bins = 18
        phase_bins = np.linspace(-np.pi, np.pi, n_bins + 1)
        mean_amp = np.zeros(n_bins)

        for i in range(n_bins):
            mask = (theta_phase >= phase_bins[i]) & (theta_phase < phase_bins[i + 1])
            if np.any(mask):
                mean_amp[i] = np.mean(gamma_amp[mask])

        # Normalize and compute entropy
        mean_amp = mean_amp / np.sum(mean_amp)
        pac_entropy = -np.sum(mean_amp * np.log(mean_amp + 1e-10))
        features.append(pac_entropy)

    except:
        features.append(0)

    return np.array(features, dtype=np.float32)


# ---------- MULTI-CHANNEL KOOPMAN FEATURES ----------

def extract_multichannel_koopman(segment, sfreq):
    """Extract Koopman features from multiple channel combinations"""
    features = []

    n_channels = min(segment.shape[0], 5)  # Use up to 5 channels

    # Pairwise channel analysis
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            try:
                # Joint DMD on channel pair
                joint_data = np.vstack([segment[i:i + 1], segment[j:j + 1]])
                delay = 10
                n_embed = joint_data.shape[1] - delay

                if n_embed > 50:
                    X_joint = np.vstack([joint_data[:, k:k + n_embed]
                                         for k in range(0, delay, 5)])

                    dmd = DMD(svd_rank=4, exact=True)
                    dmd.fit(X_joint)

                    # Coupling strength from singular values
                    U, s, Vh = np.linalg.svd(dmd.modes, full_matrices=False)
                    coupling_strength = s[1] / s[0] if len(s) > 1 else 0
                    features.append(coupling_strength)

                    # Phase synchronization from eigenvalues
                    eig_phases = np.angle(dmd.eigs)
                    phase_sync = np.std(eig_phases)
                    features.append(phase_sync)
                else:
                    features.extend([0, 0])

            except:
                features.extend([0, 0])

    # Pad if fewer channel pairs
    expected_features = (n_channels * (n_channels - 1)) // 2 * 2
    if len(features) < expected_features:
        features.extend([0] * (expected_features - len(features)))

    return np.array(features[:20], dtype=np.float32)  # Limit to 20 features


# ---------- SPECTRAL KOOPMAN FEATURES ----------

def extract_spectral_koopman_features(segment, sfreq):
    """Koopman analysis in spectral domain"""
    features = []

    # Compute power spectral density
    freqs, psd = welch(segment, fs=sfreq, nperseg=min(256, segment.shape[1] // 4))

    # Apply DMD to PSD matrix
    try:
        if psd.shape[1] > 50:
            dmd = DMD(svd_rank=3, exact=True)
            dmd.fit(psd.T)

            eigs = np.abs(dmd.eigs)
            features.extend([
                np.mean(eigs),
                np.std(eigs),
                np.max(eigs) / (np.min(eigs) + 1e-10),  # Dynamic range
            ])
        else:
            features.extend([0, 0, 0])

    except:
        features.extend([0, 0, 0])

    # Spectral entropy in each band
    for band_name, (low, high) in list(FREQ_BANDS.items())[:4]:  # First 4 bands
        band_mask = (freqs >= low) & (freqs <= high)
        if np.any(band_mask):
            band_psd = psd[:, band_mask]
            # Normalize
            band_psd_norm = band_psd / np.sum(band_psd, axis=1, keepdims=True)
            # Entropy
            entropy = -np.sum(band_psd_norm * np.log(band_psd_norm + 1e-10), axis=1)
            features.append(np.mean(entropy))
        else:
            features.append(0)

    return np.array(features, dtype=np.float32)


# ---------- MAIN FEATURE EXTRACTION ----------

def extract_all_enhanced_features(segment, sfreq):
    """Extract comprehensive enhanced Koopman features"""
    all_features = []

    # 1. Enhanced PyDMD features
    if USE_PYDMD:
        if USE_MULTIPLE_DELAYS:
            for delay in [10, 20, 30]:
                pydmd_feats = extract_enhanced_pydmd_features(segment, sfreq, delay)
                if pydmd_feats is not None:
                    all_features.extend(pydmd_feats)
        else:
            pydmd_feats = extract_enhanced_pydmd_features(segment, sfreq, 20)
            if pydmd_feats is not None:
                all_features.extend(pydmd_feats)

    # 2. Time-frequency features (NEW)
    if USE_TIME_FREQUENCY:
        tf_feats = extract_time_frequency_features(segment, sfreq)
        all_features.extend(tf_feats)

    # 3. Wavelet-Koopman features (NEW)
    if USE_WAVELET_FEATURES:
        wavelet_feats = extract_wavelet_koopman_features(segment, sfreq)
        all_features.extend(wavelet_feats)

    # 4. Enhanced band-specific DMD
    if USE_BAND_SPECIFIC:
        band_feats = extract_enhanced_band_dmd(segment, sfreq)
        all_features.extend(band_feats)

    # 5. Multi-channel Koopman (ENHANCED)
    multichannel_feats = extract_multichannel_koopman(segment, sfreq)
    all_features.extend(multichannel_feats)

    # 6. Spectral Koopman features (NEW)
    spectral_feats = extract_spectral_koopman_features(segment, sfreq)
    all_features.extend(spectral_feats)

    # 7. Original pykoopman features (if available)
    if USE_PYKOOPMAN and HAS_PYKOOPMAN:
        try:
            from enhanced_koopman_extractor import extract_pykoopman_features
            pk_feats = extract_pykoopman_features(segment, sfreq)
            all_features.extend(pk_feats)
        except:
            pass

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
    print("Enhanced Koopman Feature Extraction")
    print("=" * 60)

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
                features = extract_all_enhanced_features(segment, sfreq)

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

        # Feature breakdown
        print(f"\nEnhanced feature breakdown:")
        print(f"  Total features: {X.shape[1]}")
        print(f"  ~18 features per delay (3 delays) = ~54")
        print(f"  42 time-frequency features (6 bands × 7)")
        print(f"  20 wavelet-Koopman features")
        print(f"  25 band-specific DMD features")
        print(f"  20 multi-channel features")
        print(f"  7 spectral Koopman features")

        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Save
        np.savez(OUTPUT_FILE,
                 X=X,
                 X_scaled=X_scaled,
                 y=y,
                 feature_names=None)  # Could add feature names if needed

        print(f"\nSaved to {OUTPUT_FILE}")

        # Quick validation
        from sklearn.svm import SVC
        from sklearn.model_selection import cross_val_score, StratifiedKFold

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        clf = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')
        scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring='roc_auc')

        print(f"\nQuick validation (AUC): {scores.mean():.3f} ± {scores.std():.3f}")

    else:
        print("\nNo valid features extracted!")