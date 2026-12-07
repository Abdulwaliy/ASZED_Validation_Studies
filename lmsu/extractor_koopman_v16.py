"""extractor_koopman_v16: v15 with two fixes (see CHANGES in extract_channel_koopman_coupling and
extract_hierarchical_koopman_balanced). All other features are identical to v15."""
#!/usr/bin/env python3
"""
koopman_balanced_extractor.py
Balanced Koopman-only feature extraction with similar complexity to the mixed approach.
Targets ~170 features with equivalent computational cost and information density.
"""
import warnings
import numpy as np
import mne
from pathlib import Path
from mne.filter import notch_filter, filter_data
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy.stats import kurtosis, skew, entropy
from scipy.linalg import hankel

warnings.filterwarnings('ignore')

# Import Koopman libraries
try:
    from pydmd import DMD, HODMD, BOPDMD, FbDMD, MrDMD, SpDMD, CDMD

    HAS_PYDMD = True
except ImportError:
    HAS_PYDMD = False
    print("ERROR: PyDMD not found. Install with: pip install pydmd")
    raise

# ---------- CONFIGURATION ----------
DATASET = 'lmsu'
DATA_DIR = Path('../data/lmsu')
OUTPUT_FILE = 'koopman_features.npz'
SFREQ = None
L_FREQ, H_FREQ = 1.0, 63.5
NOTCH_FREQ = 50.0

# Balanced parameters - similar computational cost to mixed approach
SEGMENT_LENGTH = 8.0  # seconds
SEGMENT_OVERLAP = 0.5
DMD_RANKS = [3, 5]  # Reduced from [3, 5, 7, 10]
DELAYS = [10, 20, 30]  # Reduced from [5, 10, 15, 20, 25, 30, 40]

# Core frequency bands (reduced from extended set)
FREQ_BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 50),
    'high_gamma': (50, 63.5)
}


# ---------- CORE DMD FEATURES (STREAMLINED) ----------

def extract_core_dmd_features(X, method='standard', rank=5):
    """Extract essential DMD features - streamlined for efficiency"""
    features = []

    try:
        if method == 'standard':
            dmd = DMD(svd_rank=rank, exact=True)
        elif method == 'higher_order':
            dmd = HODMD(svd_rank=rank, d=2)
        elif method == 'sparse':
            dmd = SpDMD(svd_rank=rank, gamma=1.0)
        else:
            dmd = DMD(svd_rank=rank, exact=True)

        dmd.fit(X)

        # Eigenvalue features (core set)
        eigs = np.array(dmd.eigs, dtype=complex)
        eig_mags = np.abs(eigs)
        eig_phases = np.angle(eigs)

        # Essential magnitude statistics
        features.extend([
            np.mean(eig_mags),
            np.std(eig_mags),
            np.max(eig_mags),
            np.min(eig_mags),
            kurtosis(eig_mags),
            np.sum(eig_mags > 0.95),  # Near unit circle
            np.sum(eig_mags < 0.5),  # Near origin
        ])

        # Essential phase features
        phase_coherence = np.abs(np.mean(np.exp(1j * eig_phases)))
        features.extend([
            phase_coherence,
            np.std(eig_phases),
            np.mean(np.sin(eig_phases)),
            np.mean(np.cos(eig_phases)),
        ])

        # Mode energy (simplified)
        modes = dmd.modes
        if modes.shape[0] > 0:
            mode_energies = np.sum(np.abs(modes) ** 2, axis=0)
            features.extend([
                np.std(mode_energies),
                mode_energies[0] / (np.sum(mode_energies) + 1e-10),  # Dominant mode
            ])
        else:
            features.extend([0, 0])

        # Amplitude features (if available)
        if hasattr(dmd, 'amplitudes'):
            amps = np.abs(dmd.amplitudes)
            features.extend([
                np.mean(amps),
                np.std(amps),
            ])
        else:
            features.extend([0, 0])

    except Exception as e:
        features.extend([0] * 15)  # Consistent size per DMD variant

    return np.array(features[:15], dtype=np.float32)


def extract_enhanced_dmd_features(segment, sfreq):
    """Enhanced DMD features with multiple delays - balanced approach"""
    features = []

    # Use 3 delays and 3 DMD variants for balance
    dmd_methods = ['standard', 'higher_order', 'sparse']  # Reduced from 5 methods

    for delay in DELAYS:  # 3 delays
        n_embed = segment.shape[1] - delay
        if n_embed < 100:
            # Add zeros for failed cases to maintain consistent dimensionality
            features.extend([0] * (len(dmd_methods) * 15))
            continue

        # Create embedding with reduced overlap for efficiency
        X = []
        for i in range(0, delay, max(1, delay // 3)):
            if i + n_embed <= segment.shape[1]:
                X.append(segment[:, i:i + n_embed])
        X = np.vstack(X) if X else segment[:, :n_embed]

        # Apply each DMD method
        for method in dmd_methods:
            feats = extract_core_dmd_features(X, method, rank=5)
            features.extend(feats)

    return np.array(features, dtype=np.float32)  # 3 delays × 3 methods × 15 features = 135 features


def extract_band_specific_koopman(segment, sfreq):
    """Band-specific Koopman analysis - streamlined"""
    features = []

    # Filter data into core bands
    band_data = {}
    for band_name, (low, high) in FREQ_BANDS.items():
        band_data[band_name] = filter_data(segment, sfreq, low, high, verbose=False)

    # Within-band features (streamlined)
    for band_name, data in band_data.items():
        try:
            delay = 15
            n_embed = data.shape[1] - delay

            if n_embed < 50:
                features.extend([0] * 4)
                continue

            X_band = np.vstack([data[:, i:i + n_embed]
                                for i in range(0, delay, 5)])

            # Use appropriate DMD variant based on band characteristics
            if 'gamma' in band_name:
                dmd = SpDMD(svd_rank=3, gamma=0.5)
            else:
                dmd = DMD(svd_rank=3, exact=True)

            dmd.fit(X_band)

            eigs = np.array(dmd.eigs, dtype=complex)
            features.extend([
                np.mean(np.abs(eigs)),
                np.std(np.abs(eigs)),
                np.mean(np.angle(eigs)),
                np.sum(np.abs(eigs) > 0.9),  # Stability measure
            ])

        except:
            features.extend([0] * 4)

    return np.array(features, dtype=np.float32)  # 6 bands × 4 features = 24 features


def extract_channel_koopman_coupling(segment, sfreq):
    """Koopman-based coupling between channels - balanced"""
    features = []
    n_channels = min(segment.shape[0], 3)  # Limit to first 3 channels

    # Pairwise coupling (limited pairs for efficiency)
    pair_count = 0
    max_pairs = 3  # Reduced from 10

    for i in range(n_channels):
        for j in range(i + 1, n_channels):  # v16: all pairs among the first 3 channels (v15 built only 2 adjacent pairs)
            if pair_count >= max_pairs:
                break

            try:
                joint_data = np.vstack([segment[i:i + 1], segment[j:j + 1]])
                delay = 10
                n_embed = joint_data.shape[1] - delay

                if n_embed > 80:
                    X_joint = np.vstack([joint_data[:, k:k + n_embed]
                                         for k in range(0, delay, 5)])

                    # Joint DMD
                    dmd = DMD(svd_rank=4, exact=True)
                    dmd.fit(X_joint)

                    # Essential coupling measures
                    U, s, Vh = np.linalg.svd(dmd.modes, full_matrices=False)
                    coupling_strength = s[1] / s[0] if len(s) > 1 else 0

                    # Phase synchronization
                    eig_phases = np.angle(dmd.eigs)
                    phase_sync = 1 - np.std(eig_phases) / np.pi

                    features.extend([coupling_strength, phase_sync])
                else:
                    features.extend([0, 0])

                pair_count += 1
            except:
                features.extend([0, 0])
                pair_count += 1

    # Pad to consistent size
    while len(features) < max_pairs * 2:
        features.extend([0, 0])

    return np.array(features[:max_pairs * 2], dtype=np.float32)  # 3 pairs × 2 features = 6 features


MRDMD_MAX_LEVEL = 2
MRDMD_MAX_CYCLES = 20  # v16: modes with <= 20 cycles per window (2.5 / 5 / 10 Hz at levels 0 / 1 / 2 for 8 s segments)
_MRDMD_ERRORS = []


def extract_hierarchical_koopman_balanced(segment, sfreq):
    """Multi-resolution DMD analysis - balanced version.
    v16: updated for the PyDMD >= 1.0 API (MrDMD takes a DMD instance; partial_eigs is a method)
    and MRDMD_MAX_CYCLES raised from the default 1, which kept no modes on 1-63 Hz EEG."""
    features = []
    try:
        delay = 20
        n_embed = segment.shape[1] - delay
        if n_embed > 200:
            X = segment[:2, :n_embed]  # Use only first 2 channels for efficiency
            mrdmd = MrDMD(DMD(svd_rank=3), max_level=MRDMD_MAX_LEVEL, max_cycles=MRDMD_MAX_CYCLES)
            mrdmd.fit(X)
            n_levels = MRDMD_MAX_LEVEL + 1
            level_eigs = [np.asarray(mrdmd.partial_eigs(level)) for level in range(n_levels)]
            for level in range(2):  # features from the two coarsest levels
                eigs = level_eigs[level]
                if len(eigs) > 0:
                    features.extend([np.mean(np.abs(eigs)), np.std(np.abs(eigs)), len(eigs)])
                else:
                    features.extend([0, 0, 0])
            level_means = [np.mean(np.abs(e)) for e in level_eigs if len(e) > 0]
            features.append(np.std(level_means) if len(level_means) > 1 else 0)
        else:
            features.extend([0] * 7)
    except Exception as e:
        _MRDMD_ERRORS.append(repr(e))
        features.extend([0] * 7)
    return np.array(features[:7], dtype=np.float32)  # 7 features total


def extract_all_balanced_koopman_features(segment, sfreq):
    """Extract balanced Koopman features - similar complexity to mixed approach"""
    all_features = []

    # 1. Enhanced DMD features (core component)
    enhanced_feats = extract_enhanced_dmd_features(segment, sfreq)
    all_features.extend(enhanced_feats)  # 135 features

    # 2. Band-specific Koopman
    band_feats = extract_band_specific_koopman(segment, sfreq)
    all_features.extend(band_feats)  # 24 features

    # 3. Channel coupling via Koopman
    coupling_feats = extract_channel_koopman_coupling(segment, sfreq)
    all_features.extend(coupling_feats)  # 6 features

    # 4. Hierarchical Koopman (streamlined)
    hierarchical_feats = extract_hierarchical_koopman_balanced(segment, sfreq)
    all_features.extend(hierarchical_feats)  # 7 features

    # Total: 135 + 24 + 6 + 7 = 172 features (similar to mixed approach ~170)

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
    print("Balanced Koopman-Only Feature Extraction for Schizophrenia Detection")
    print("=" * 65)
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
        raw.pick(raw.ch_names[:19])

        # Resample for efficiency
        sfreq = 128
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
                features = extract_all_balanced_koopman_features(segment, sfreq)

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

        print(f"\nBalanced Koopman feature breakdown:")
        print(f"  Total features: {X.shape[1]}")
        print(f"  Enhanced DMD: 135 features (3 delays × 3 methods × 15 features)")
        print(f"  Band-specific: 24 features (6 bands × 4 features)")
        print(f"  Channel coupling: 6 features (3 pairs × 2 features)")
        print(f"  Hierarchical: 7 features (multi-resolution analysis)")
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