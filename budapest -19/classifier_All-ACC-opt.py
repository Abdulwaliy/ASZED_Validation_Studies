#!/usr/bin/env python3
"""
enhanced_residual_classifier_v2_threshold_optimized.py
Advanced classifier with automatic threshold optimization per fold.
Modified to use 0.3 as default threshold throughout.
MODIFIED: Accuracy is now the KEY METRIC for model selection and early stopping.
MODIFIED: Tracks highest AUC at best accuracy level for tie-breaking.
MODIFIED: Simplified threshold reporting - only finds and reports optimal, doesn't alter metrics.
"""
import argparse
import numpy as np
import warnings
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Callback
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, f1_score, \
    precision_recall_curve
import matplotlib.pyplot as plt
import os

# ========== ADD THIS SECTION - CONSOLE OUTPUT LOGGING ==========
import sys
from datetime import datetime


class TeeOutput:
    """Class to duplicate console output to both console and file"""

    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', buffering=1)  # Line buffering for real-time writing

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# Create log filename based on the current script name
script_name = os.path.basename(__file__)
log_filename = script_name.replace('.py', '_LOG.txt')

# Redirect stdout to both console and file
tee = TeeOutput(log_filename)
sys.stdout = tee
sys.stderr = tee  # Also capture error messages

print(f"Console output is being logged to: {log_filename}")
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)
# ========== END OF CONSOLE OUTPUT LOGGING SECTION ==========


warnings.filterwarnings('ignore')

# Enable mixed precision if available
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
except Exception:
    pass

# ---------- CONFIGURATION ----------
DEFAULT_INPUT_FILE = 'features/all_features_no_notch.npz'
FALLBACK_FILES = []

# Enhanced training parameters
BATCH_SIZE = 32
EPOCHS = 300
INITIAL_LR = 5e-4
MIN_LR = 1e-7
PATIENCE = 60

# Enhanced architecture hyperparameters
INITIAL_FEATURES = 256
DROPOUT_RATE = 0.4
L2_REGULARIZATION = 5e-5
L1_REGULARIZATION = 1e-5
LABEL_SMOOTHING = 0.05

# DEFAULT THRESHOLD - Changed from 0.5 to 0.3
DEFAULT_THRESHOLD = 0.5


# ---------- CUSTOM METRIC FOR 0.3 THRESHOLD ----------

class ThresholdedAccuracy(tf.keras.metrics.Metric):
    """Custom accuracy metric with configurable threshold"""

    def __init__(self, threshold=0.3, name='accuracy', **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.total = self.add_weight(name='total', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Flatten inputs
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
        y_pred = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)

        # Apply threshold
        y_pred_thresholded = tf.cast(y_pred >= self.threshold, tf.float32)

        # Calculate matches
        matches = tf.cast(tf.equal(y_true, y_pred_thresholded), tf.float32)

        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, tf.float32)
            sample_weight = tf.reshape(sample_weight, [-1])
            matches = tf.multiply(matches, sample_weight)
            self.total.assign_add(tf.reduce_sum(sample_weight))
        else:
            self.total.assign_add(tf.cast(tf.size(y_true), tf.float32))

        self.true_positives.assign_add(tf.reduce_sum(matches))

    def result(self):
        return tf.divide(self.true_positives, self.total)

    def reset_state(self):
        self.true_positives.assign(0.)
        self.total.assign(0.)

    def get_config(self):
        config = super().get_config()
        config.update({"threshold": self.threshold})
        return config


# ---------- CUSTOM LAYERS ----------

class FeatureWiseAttention(layers.Layer):
    """Feature-wise attention to highlight important features"""

    def __init__(self, reduction_ratio=4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.supports_masking = True

    def build(self, input_shape):
        channels = input_shape[-1]
        self.fc1 = layers.Dense(channels // self.reduction_ratio, activation='relu')
        self.fc2 = layers.Dense(channels, activation='sigmoid')

    def call(self, inputs, training=None):
        # Global average pooling simulation
        avg_pool = tf.reduce_mean(inputs, axis=range(1, len(inputs.shape) - 1), keepdims=True)

        # Squeeze and excitation
        squeeze = self.fc1(avg_pool)
        excitation = self.fc2(squeeze)

        # Scale
        return inputs * excitation

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio
        })
        return config


class StochasticDepth(layers.Layer):
    """Stochastic depth for regularization"""

    def __init__(self, survival_probability=0.8, **kwargs):
        super().__init__(**kwargs)
        self.survival_probability = survival_probability
        self.supports_masking = True

    def call(self, inputs, training=None):
        if not training:
            return inputs

        # Generate random uniform
        batch_size = tf.shape(inputs)[0]
        random_tensor = self.survival_probability
        random_tensor += tf.random.uniform([batch_size, 1], dtype=inputs.dtype)
        binary_tensor = tf.floor(random_tensor)

        return inputs * binary_tensor / self.survival_probability

    def get_config(self):
        config = super().get_config()
        config.update({
            "survival_probability": self.survival_probability
        })
        return config


# ---------- ENHANCED MODEL ----------

def create_enhanced_residual_network_v2(input_dim, n_classes=2):
    inputs = layers.Input(shape=(input_dim,))

    # Initial projection with better activation
    x = layers.Dense(
        INITIAL_FEATURES,
        kernel_regularizer=keras.regularizers.l1_l2(l1=L1_REGULARIZATION, l2=L2_REGULARIZATION)
    )(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(DROPOUT_RATE / 3)(x)

    # Apply initial attention
    x = FeatureWiseAttention(reduction_ratio=8)(x)

    def enhanced_residual_block(x, units, dropout_rate=DROPOUT_RATE, stochastic_depth_rate=0.1):
        shortcut = x

        # First dense layer
        x = layers.Dense(
            units,
            kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(alpha=0.1)(x)
        x = layers.Dropout(dropout_rate / 3)(x)

        # Second dense layer
        x = layers.Dense(
            units,
            kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION)
        )(x)
        x = layers.BatchNormalization()(x)

        # Channel attention
        attention = layers.Dense(units, activation='sigmoid',
                                 kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION))(x)
        x = layers.Multiply()([x, attention])

        # Adjust shortcut if needed
        if shortcut.shape[-1] != units:
            shortcut = layers.Dense(units)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)

        # Stochastic depth
        x = StochasticDepth(survival_probability=1.0 - stochastic_depth_rate)(x)

        # Residual connection
        x = layers.Add()([shortcut, x])
        x = layers.LeakyReLU(alpha=0.1)(x)
        x = layers.Dropout(dropout_rate)(x)

        return x

    # Multi-scale features collection
    features = []

    # Progressive blocks with increasing stochastic depth
    x = enhanced_residual_block(x, 256, stochastic_depth_rate=0.05)
    features.append(layers.GlobalAveragePooling1D()(layers.Reshape((1, -1))(x)))

    x = enhanced_residual_block(x, 192, stochastic_depth_rate=0.1)
    features.append(layers.GlobalAveragePooling1D()(layers.Reshape((1, -1))(x)))

    x = enhanced_residual_block(x, 128, stochastic_depth_rate=0.15)
    features.append(layers.GlobalAveragePooling1D()(layers.Reshape((1, -1))(x)))

    x = enhanced_residual_block(x, 96, stochastic_depth_rate=0.2)
    features.append(layers.GlobalAveragePooling1D()(layers.Reshape((1, -1))(x)))

    x = enhanced_residual_block(x, 64, stochastic_depth_rate=0.25)
    features.append(layers.GlobalAveragePooling1D()(layers.Reshape((1, -1))(x)))

    x = enhanced_residual_block(x, 48, stochastic_depth_rate=0.3)

    # Concatenate multi-scale features
    all_features = [x] + features
    fusion = layers.Concatenate()(all_features)

    # Final feature processing with attention
    fusion = layers.Dense(64, kernel_regularizer=keras.regularizers.l1_l2(l1=L1_REGULARIZATION, l2=L2_REGULARIZATION))(
        fusion)
    fusion = layers.BatchNormalization()(fusion)
    fusion = layers.LeakyReLU(alpha=0.1)(fusion)
    fusion = FeatureWiseAttention(reduction_ratio=4)(fusion)
    fusion = layers.Dropout(DROPOUT_RATE)(fusion)

    # Main classification path
    x = layers.Dense(32, kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION))(fusion)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(DROPOUT_RATE)(x)

    x = layers.Dense(16, kernel_regularizer=keras.regularizers.l2(L2_REGULARIZATION))(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(DROPOUT_RATE / 2)(x)

    # Output layer
    if n_classes == 2:
        outputs = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
    else:
        outputs = layers.Dense(n_classes, activation='softmax', dtype='float32')(x)

    model = Model(inputs, outputs, name='enhanced_residual_network_v2')
    return model


# ---------- THRESHOLD OPTIMIZATION ----------

def find_optimal_threshold(y_true, y_pred_proba, metric='accuracy'):
    """
    Find the optimal threshold that maximizes the specified metric.
    Simplified version - just finds and returns the optimal threshold.
    """
    # Test thresholds from 0.01 to 0.99
    thresholds = np.arange(0.01, 1.0, 0.01)
    scores = []

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)

        if metric == 'accuracy':
            score = accuracy_score(y_true, y_pred)
        elif metric == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == 'youden':
            # Youden's J statistic = sensitivity + specificity - 1
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            score = sensitivity + specificity - 1
        elif metric == 'gmean':
            # Geometric mean of sensitivity and specificity
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            score = np.sqrt(sensitivity * specificity)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        scores.append(score)

    # Find the optimal threshold
    best_idx = np.argmax(scores)
    optimal_threshold = thresholds[best_idx]
    best_score = scores[best_idx]

    return optimal_threshold, best_score


# ---------- DATA AUGMENTATION ----------

def augment_features(X, y, augmentation_factor=0.1, noise_factor=0.05):
    """Simple feature augmentation"""
    X_aug = X.copy()

    # Add Gaussian noise
    noise = np.random.normal(0, noise_factor, X.shape)
    X_aug += noise

    # Random scaling
    scale = np.random.uniform(1 - augmentation_factor, 1 + augmentation_factor, (X.shape[0], 1))
    X_aug *= scale

    return X_aug, y


# ---------- ENHANCED CALLBACKS ----------

class CosineAnnealingLR(Callback):
    """Cosine annealing learning rate schedule"""

    def __init__(self, initial_lr, min_lr, epochs_per_cycle=50):
        super().__init__()
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.epochs_per_cycle = epochs_per_cycle

    def on_epoch_begin(self, epoch, logs=None):
        cycle_position = epoch % self.epochs_per_cycle
        lr = self.min_lr + (self.initial_lr - self.min_lr) * 0.5 * (
                1 + np.cos(np.pi * cycle_position / self.epochs_per_cycle)
        )
        self.model.optimizer.learning_rate.assign(lr)


class BestModelSaverAccuracyAUC(Callback):
    """
    Custom callback that saves the best model based on:
    1. Primary: Highest validation accuracy
    2. Secondary: Highest validation AUC when accuracy is tied
    """

    def __init__(self, filepath, verbose=1):
        super().__init__()
        self.filepath = filepath
        self.verbose = verbose
        self.best_val_acc = -np.inf
        self.best_val_auc_at_best_acc = -np.inf
        self.best_epoch = 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        val_acc = logs.get('val_accuracy', 0)
        val_auc = logs.get('val_auc', 0)

        save_model = False
        reason = ""

        # Check if we have a better accuracy
        if val_acc > self.best_val_acc:
            save_model = True
            reason = f"accuracy improved from {self.best_val_acc:.4f} to {val_acc:.4f}"
            self.best_val_acc = val_acc
            self.best_val_auc_at_best_acc = val_auc
            self.best_epoch = epoch

        # Check if we have same accuracy but better AUC
        elif val_acc == self.best_val_acc and val_auc > self.best_val_auc_at_best_acc:
            save_model = True
            reason = f"AUC improved from {self.best_val_auc_at_best_acc:.4f} to {val_auc:.4f} at same accuracy {val_acc:.4f}"
            self.best_val_auc_at_best_acc = val_auc
            self.best_epoch = epoch

        if save_model:
            if self.verbose > 0:
                print(f"\nEpoch {epoch + 1}: {reason}, saving model to {self.filepath}")
            self.best_weights = self.model.get_weights()
            self.model.save_weights(self.filepath)

            if val_acc == 1.0:
                print(f"\n*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH {epoch + 1} WITH AUC {val_auc:.4f}! ***\n")

    def on_train_end(self, logs=None):
        if self.best_weights is not None and self.verbose > 0:
            print(
                f"\nRestoring best model from epoch {self.best_epoch + 1} with accuracy {self.best_val_acc:.4f} and AUC {self.best_val_auc_at_best_acc:.4f}")
            self.model.set_weights(self.best_weights)


def create_enhanced_callbacks(patience=60, min_lr=1e-7, model_path='models/best_model.h5', initial_lr=5e-4):
    """
    MODIFIED: Uses custom callback for accuracy-first, AUC-second model selection
    """
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=False,  # We handle this in our custom callback
            mode='max',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience // 3,
            min_lr=min_lr,
            verbose=1
        ),
        BestModelSaverAccuracyAUC(
            filepath=model_path,
            verbose=1
        ),
        CosineAnnealingLR(
            initial_lr=initial_lr,
            min_lr=min_lr,
            epochs_per_cycle=50
        )
    ]
    return callbacks


# ---------- EVALUATION ----------

def evaluate_model_v2(model, X_test, y_test, fold=None):
    """
    Simplified evaluation - just reports metrics at the default threshold.
    Returns the predicted probabilities for optional threshold analysis.
    """
    y_pred_proba = model.predict(X_test, verbose=0)

    if y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 1:
        y_pred_proba = y_pred_proba.flatten()
    elif y_pred_proba.ndim == 2:
        y_pred_proba = y_pred_proba[:, 1]

    # Use default threshold
    y_pred = (y_pred_proba >= DEFAULT_THRESHOLD).astype(int)

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    if fold is not None:
        print(f"\n--- Fold {fold} Results (threshold={DEFAULT_THRESHOLD}) ---")
    else:
        print(f"\n--- Test Results (threshold={DEFAULT_THRESHOLD}) ---")

    print(f"**ACCURACY: {acc:.4f}**")
    print(f"AUC: {auc:.4f}")

    if '1' in report:
        print(f"Sensitivity (Recall): {report['1']['recall']:.4f}")
        print(f"Precision: {report['1']['precision']:.4f}")
        print(f"F1-Score: {report['1']['f1-score']:.4f}")
    if '0' in report:
        print(f"Specificity: {report['0']['recall']:.4f}")

    results = {
        'accuracy': acc,
        'auc': auc,
        'sensitivity': report.get('1', {}).get('recall', 0),
        'specificity': report.get('0', {}).get('recall', 0),
        'precision': report.get('1', {}).get('precision', 0),
        'f1': report.get('1', {}).get('f1-score', 0),
        'confusion_matrix': cm,
        'y_pred_proba': y_pred_proba  # Store for threshold analysis if needed
    }

    return results


# ---------- DATA LOADING ----------

def load_features(preferred_file):
    """Load X (unscaled) and y"""
    tried = []
    for file in [preferred_file] + FALLBACK_FILES:
        tried.append(file)
        try:
            data = np.load(file)
            if 'X' in data:
                X = data['X']
                print(f"Loaded {file}: using unscaled 'X' ({X.shape})")
            elif 'X_scaled' in data:
                X = data['X_scaled']
                print(f"WARNING: Loaded {file}: only 'X_scaled' present ({X.shape})")
            else:
                raise KeyError("No X or X_scaled in file")
            y = data['y']
            return X, y
        except Exception:
            continue

    raise FileNotFoundError(f"No feature file found among tried: {tried}")


def compute_sample_weights(y_train):
    """Enhanced sample weights with smoothing"""
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    # Smooth the weights slightly
    class_weights = 0.9 * class_weights + 0.1 * np.ones_like(class_weights)
    sample_weights = np.array([class_weights[int(label)] for label in y_train], dtype=np.float32)
    return sample_weights


# ---------- MAIN ----------

def main():
    parser = argparse.ArgumentParser(
        description="Enhanced residual classifier v2 - Accuracy optimized with AUC tie-breaking")
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT_FILE)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--lr', type=float, default=INITIAL_LR)
    parser.add_argument('--min_lr', type=float, default=MIN_LR)
    parser.add_argument('--patience', type=int, default=PATIENCE)
    parser.add_argument('--model_prefix', type=str, default='ALL')
    parser.add_argument('--augment', action='store_true', help='Use data augmentation')
    parser.add_argument('--threshold_metric', type=str, default='accuracy',
                        choices=['accuracy', 'f1', 'youden', 'gmean'],
                        help='Metric to optimize for threshold selection')
    args = parser.parse_args()

    print("Enhanced Residual Network v2 - ACCURACY OPTIMIZED (with AUC tie-breaking)")
    print(f"Using threshold: {DEFAULT_THRESHOLD} for all evaluations")
    print("=" * 60)

    X, y = load_features(args.input)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {np.bincount(y)}")

    n_classes = len(np.unique(y))
    n_splits = min(10, np.min(np.bincount(y)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    all_results = []
    all_optimal_thresholds = []
    best_fold_accuracy = 0
    best_fold_auc = 0
    best_fold_number = 0

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n{'=' * 60}")
        print(f"FOLD {fold}/{n_splits}")
        print('=' * 60)

        X_train_raw, X_val_raw = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Per-fold scaling
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_val = scaler.transform(X_val_raw)

        # Optional augmentation
        if args.augment:
            X_train_aug, y_train_aug = augment_features(X_train, y_train)
            X_train = np.vstack([X_train, X_train_aug])
            y_train = np.hstack([y_train, y_train_aug])

        if fold == 1:
            print(f"\nModel input dim: {X.shape[1]}, number of classes: {n_classes}")

        model = create_enhanced_residual_network_v2(X.shape[1], n_classes)

        # Compile with label smoothing and custom threshold metric
        if n_classes == 2:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=args.lr),
                loss=keras.losses.BinaryCrossentropy(label_smoothing=LABEL_SMOOTHING),
                metrics=[ThresholdedAccuracy(threshold=DEFAULT_THRESHOLD), tf.keras.metrics.AUC(name='auc')]
            )
        else:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=args.lr),
                loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
                metrics=[ThresholdedAccuracy(threshold=DEFAULT_THRESHOLD), tf.keras.metrics.AUC(name='auc')]
            )

        # Sample weights
        sample_weights = compute_sample_weights(y_train)

        model_path = f"models/{args.model_prefix}_fold{fold}_best.h5"
        callbacks = create_enhanced_callbacks(
            patience=args.patience,
            min_lr=args.min_lr,
            model_path=model_path,
            initial_lr=args.lr
        )

        print(f"\nTraining fold {fold} (selecting best model by accuracy, then AUC)...")

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            sample_weight=sample_weights,
            callbacks=callbacks,
            verbose=1
        )

        # Load best weights
        if os.path.exists(model_path):
            model.load_weights(model_path)

        # Evaluate
        results = evaluate_model_v2(model, X_val, y_val, fold=fold)

        all_results.append(results)

        # Find optimal threshold (just for reporting at the end)
        optimal_threshold, _ = find_optimal_threshold(
            y_val, results['y_pred_proba'],
            metric=args.threshold_metric
        )
        all_optimal_thresholds.append(optimal_threshold)

        # Track best fold by accuracy (with AUC as tiebreaker)
        if results['accuracy'] > best_fold_accuracy or \
                (results['accuracy'] == best_fold_accuracy and results['auc'] > best_fold_auc):
            best_fold_accuracy = results['accuracy']
            best_fold_auc = results['auc']
            best_fold_number = fold
            print(
                f"\n*** NEW BEST FOLD: Fold {fold} with accuracy {results['accuracy']:.4f} and AUC {results['auc']:.4f} ***")

        # If we achieved 100% accuracy
        if results['accuracy'] == 1.0:
            print(f"\n*** ACHIEVED 100% ACCURACY ON FOLD {fold}! ***")

        tf.keras.backend.clear_session()

    # Summary
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    print(
        f"\n**BEST FOLD: Fold {best_fold_number} with accuracy {best_fold_accuracy:.4f} and AUC {best_fold_auc:.4f}**")

    # Show metrics summary
    print("\nMetrics Summary (all at threshold={:.1f}):".format(DEFAULT_THRESHOLD))
    metrics = ['accuracy', 'auc', 'sensitivity', 'specificity', 'precision', 'f1']
    for metric in metrics:
        vals = [r[metric] for r in all_results]
        mean_val = np.mean(vals)
        std_val = np.std(vals)
        min_val = np.min(vals)
        max_val = np.max(vals)
        if metric == 'accuracy':
            print(f"  **{metric.upper()}: {mean_val:.4f} ± {std_val:.4f} (min: {min_val:.4f}, max: {max_val:.4f})**")
        else:
            print(f"  {metric.upper()}: {mean_val:.4f} ± {std_val:.4f} (min: {min_val:.4f}, max: {max_val:.4f})")

    # Count perfect folds
    perfect_folds = sum(1 for r in all_results if r['accuracy'] == 1.0)
    print(f"\nPerfect accuracy folds: {perfect_folds}/{n_splits}")

    # Show per-fold accuracy and AUC
    print("\nPer-Fold Results:")
    for i, r in enumerate(all_results, 1):
        marker = " <- BEST" if i == best_fold_number else ""
        print(f"  Fold {i}: Accuracy={r['accuracy']:.4f}, AUC={r['auc']:.4f}{marker}")

    # Report optimal thresholds at the end
    print("\n" + "=" * 60)
    print("OPTIMAL THRESHOLD ANALYSIS (for reference only)")
    print("=" * 60)
    print(f"Optimization metric: {args.threshold_metric}")
    print(f"\nCross-validation optimal thresholds:")
    for i, thresh in enumerate(all_optimal_thresholds, 1):
        print(f"  Fold {i}: {thresh:.3f}")
    mean_threshold = np.mean(all_optimal_thresholds)
    std_threshold = np.std(all_optimal_thresholds)
    print(f"\nMean CV optimal threshold: {mean_threshold:.3f} ± {std_threshold:.3f}")
    print(f"Threshold range: [{np.min(all_optimal_thresholds):.3f}, {np.max(all_optimal_thresholds):.3f}]")
    print(f"\nNote: All reported metrics above use the fixed threshold of {DEFAULT_THRESHOLD}")

    # Save threshold info
    threshold_info = {
        'cv_optimal_thresholds': all_optimal_thresholds,
        'cv_mean_threshold': mean_threshold,
        'threshold_metric': args.threshold_metric,
        'default_threshold': DEFAULT_THRESHOLD,
        'best_fold_number': best_fold_number,
        'best_fold_accuracy': best_fold_accuracy,
        'best_fold_auc': best_fold_auc
    }
    np.savez(f"features/{args.model_prefix}_thresholds.npz", **threshold_info)
    print(f"\nThreshold info saved to features/'{args.model_prefix}_thresholds.npz'")

    # Final Summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY - CROSS-VALIDATION RESULTS")
    print("=" * 60)
    print(f"**Best CV Fold: {best_fold_number} (Accuracy={best_fold_accuracy:.4f}, AUC={best_fold_auc:.4f})**")
    print(
        f"Mean CV Accuracy: {np.mean([r['accuracy'] for r in all_results]):.4f} ± {np.std([r['accuracy'] for r in all_results]):.4f}")
    print(
        f"Mean CV AUC: {np.mean([r['auc'] for r in all_results]):.4f} ± {np.std([r['auc'] for r in all_results]):.4f}")
    print(f"Perfect accuracy folds: {perfect_folds}/{n_splits}")
    print(f"All metrics reported at threshold: {DEFAULT_THRESHOLD}")
    print("=" * 60)

    # ========== ADD THIS AT THE END OF main() ==========
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Log file saved to: {log_filename}")
    print("=" * 60)

    # Close the log file properly
    sys.stdout = tee.terminal  # Restore original stdout
    sys.stderr = tee.terminal  # Restore original stderr
    tee.close()
    # ========== END OF ADDITIONS ==========


if __name__ == "__main__":
    main()