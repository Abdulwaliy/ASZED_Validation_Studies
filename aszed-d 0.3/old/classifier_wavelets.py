#!/usr/bin/env python3
"""
enhanced_residual_classifier_v2_threshold_optimized.py
Advanced classifier with automatic threshold optimization per fold.
Now finds optimal threshold to maximize validation accuracy.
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
DEFAULT_INPUT_FILE = 'wavelet_features.npz'
FALLBACK_FILES = []

# Enhanced training parameters
BATCH_SIZE = 32
EPOCHS = 300
INITIAL_LR = 1e-3
MIN_LR = 1e-7
PATIENCE = 60

# Enhanced architecture hyperparameters
INITIAL_FEATURES = 256
DROPOUT_RATE = 0.4
L2_REGULARIZATION = 5e-5
L1_REGULARIZATION = 1e-5
LABEL_SMOOTHING = 0.05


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

def find_optimal_threshold(y_true, y_pred_proba, metric='accuracy', verbose=False):
    """
    Find the optimal threshold that maximizes the specified metric.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        metric: Metric to optimize ('accuracy', 'f1', 'youden', 'gmean')
        verbose: Whether to print detailed information

    Returns:
        optimal_threshold: The threshold that maximizes the metric
        best_score: The best score achieved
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

    if verbose:
        print(f"\nThreshold Optimization Results:")
        print(f"  Metric: {metric}")
        print(f"  Optimal threshold: {optimal_threshold:.3f}")
        print(f"  Best {metric}: {best_score:.4f}")

        # Also show accuracy at default threshold for comparison
        default_acc = accuracy_score(y_true, (y_pred_proba >= 0.5).astype(int))
        optimized_acc = accuracy_score(y_true, (y_pred_proba >= optimal_threshold).astype(int))
        print(f"  Accuracy at threshold 0.5: {default_acc:.4f}")
        print(f"  Accuracy at optimal threshold: {optimized_acc:.4f}")
        print(f"  Improvement: {(optimized_acc - default_acc):.4f}")

    return optimal_threshold, best_score


def plot_threshold_analysis(y_true, y_pred_proba, optimal_threshold):
    """
    Plot the effect of different thresholds on various metrics.
    """
    thresholds = np.arange(0.01, 1.0, 0.01)
    accuracies = []
    f1_scores = []
    sensitivities = []
    specificities = []

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)

        accuracies.append(accuracy_score(y_true, y_pred))
        f1_scores.append(f1_score(y_true, y_pred, zero_division=0))

        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            sensitivity = 0
            specificity = 0

        sensitivities.append(sensitivity)
        specificities.append(specificity)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(thresholds, accuracies, label='Accuracy', linewidth=2)
    plt.plot(thresholds, f1_scores, label='F1-Score', linewidth=2)
    plt.axvline(x=optimal_threshold, color='r', linestyle='--', label=f'Optimal ({optimal_threshold:.3f})')
    plt.axvline(x=0.5, color='gray', linestyle=':', label='Default (0.5)')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Metrics vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(thresholds, sensitivities, label='Sensitivity (Recall)', linewidth=2)
    plt.plot(thresholds, specificities, label='Specificity', linewidth=2)
    plt.axvline(x=optimal_threshold, color='r', linestyle='--', label=f'Optimal ({optimal_threshold:.3f})')
    plt.axvline(x=0.5, color='gray', linestyle=':', label='Default (0.5)')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Sensitivity & Specificity vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    return plt.gcf()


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


class BestModelTracker(Callback):
    """Track when best model is found"""

    def __init__(self):
        super().__init__()
        self.best_val_acc = 0
        self.best_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        val_acc = logs.get('val_accuracy', 0)
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_epoch = epoch
            if val_acc == 1.0:
                print(f"\n*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH {epoch + 1}! ***\n")


def create_enhanced_callbacks(patience=60, min_lr=1e-7, model_path='best_model.h5', initial_lr=5e-4):
    callbacks = [
        EarlyStopping(
            monitor='val_auc',
            patience=patience,
            restore_best_weights=True,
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
        ModelCheckpoint(
            model_path,
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        CosineAnnealingLR(
            initial_lr=initial_lr,
            min_lr=min_lr,
            epochs_per_cycle=50
        ),
        BestModelTracker()
    ]
    return callbacks


# ---------- EVALUATION ----------

def evaluate_model_v2(model, X_test, y_test, fold=None, optimal_threshold=None, find_threshold=False,
                      threshold_metric='accuracy'):
    """
    Enhanced evaluation with optional threshold optimization.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        fold: Fold number (for display)
        optimal_threshold: Pre-computed optimal threshold to use
        find_threshold: Whether to find optimal threshold on this data
        threshold_metric: Metric to optimize when finding threshold

    Returns:
        Dictionary with results and optimal threshold (if found)
    """
    y_pred_proba = model.predict(X_test, verbose=0)

    if y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 1:
        y_pred_proba = y_pred_proba.flatten()
    elif y_pred_proba.ndim == 2:
        y_pred_proba = y_pred_proba[:, 1]

    # Find optimal threshold if requested
    if find_threshold:
        optimal_threshold, best_score = find_optimal_threshold(
            y_test, y_pred_proba, metric=threshold_metric, verbose=True
        )

    # Use optimal threshold if provided, otherwise default to 0.5
    threshold = optimal_threshold if optimal_threshold is not None else 0.5
    y_pred = (y_pred_proba >= threshold).astype(int)

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    # Also calculate accuracy with default threshold for comparison
    acc_default = accuracy_score(y_test, (y_pred_proba >= 0.5).astype(int))

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    if fold is not None:
        print(f"\n--- Fold {fold} Results ---")
    else:
        print("\n--- Test Results ---")

    print(f"Threshold used: {threshold:.3f}")
    print(f"Accuracy (optimized): {acc:.4f}")
    print(f"Accuracy (default 0.5): {acc_default:.4f}")
    print(f"Improvement: {(acc - acc_default):.4f}")
    print(f"AUC: {auc:.4f}")

    if '1' in report:
        print(f"Sensitivity (Recall): {report['1']['recall']:.4f}")
        print(f"Precision: {report['1']['precision']:.4f}")
        print(f"F1-Score: {report['1']['f1-score']:.4f}")
    if '0' in report:
        print(f"Specificity: {report['0']['recall']:.4f}")

    results = {
        'accuracy': acc,
        'accuracy_default': acc_default,
        'auc': auc,
        'sensitivity': report.get('1', {}).get('recall', 0),
        'specificity': report.get('0', {}).get('recall', 0),
        'precision': report.get('1', {}).get('precision', 0),
        'f1': report.get('1', {}).get('f1-score', 0),
        'confusion_matrix': cm,
        'optimal_threshold': threshold,
        'y_pred_proba': y_pred_proba  # Store for later analysis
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
    parser = argparse.ArgumentParser(description="Enhanced residual classifier v2 with threshold optimization")
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT_FILE)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--lr', type=float, default=INITIAL_LR)
    parser.add_argument('--min_lr', type=float, default=MIN_LR)
    parser.add_argument('--patience', type=int, default=PATIENCE)
    parser.add_argument('--model_prefix', type=str, default='WAVELETS')
    parser.add_argument('--augment', action='store_true', help='Use data augmentation')
    parser.add_argument('--threshold_metric', type=str, default='accuracy',
                        choices=['accuracy', 'f1', 'youden', 'gmean'],
                        help='Metric to optimize for threshold selection')
    parser.add_argument('--plot_threshold', action='store_true',
                        help='Plot threshold analysis for each fold')
    args = parser.parse_args()

    print("Enhanced Residual Network v2 - With Automatic Threshold Optimization")
    print("=" * 60)

    X, y = load_features(args.input)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {np.bincount(y)}")

    n_classes = len(np.unique(y))
    n_splits = min(10, np.min(np.bincount(y)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    all_results = []
    all_thresholds = []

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

        # Compile with label smoothing
        if n_classes == 2:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=args.lr),
                loss=keras.losses.BinaryCrossentropy(label_smoothing=LABEL_SMOOTHING),
                metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
            )
        else:
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=args.lr),
                loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
                metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
            )

        # Sample weights
        sample_weights = compute_sample_weights(y_train)

        model_path = f"{args.model_prefix}_fold{fold}_best.h5"
        callbacks = create_enhanced_callbacks(
            patience=args.patience,
            min_lr=args.min_lr,
            model_path=model_path,
            initial_lr=args.lr
        )

        print(f"\nTraining fold {fold}...")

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

        # Evaluate with threshold optimization
        print(f"\nOptimizing threshold for fold {fold} using {args.threshold_metric}...")
        results = evaluate_model_v2(
            model, X_val, y_val,
            fold=fold,
            find_threshold=True,
            threshold_metric=args.threshold_metric
        )

        all_results.append(results)
        all_thresholds.append(results['optimal_threshold'])

        # Plot threshold analysis if requested
        if args.plot_threshold:
            fig = plot_threshold_analysis(y_val, results['y_pred_proba'], results['optimal_threshold'])
            fig.savefig(f'{args.model_prefix}_fold{fold}_threshold_analysis.png')
            plt.close(fig)
            print(f"Threshold analysis saved to '{args.model_prefix}_fold{fold}_threshold_analysis.png'")

        # If we achieved 100% accuracy, save this configuration
        if results['accuracy'] == 1.0:
            print(f"\n*** ACHIEVED 100% ACCURACY ON FOLD {fold} WITH THRESHOLD {results['optimal_threshold']:.3f}! ***")

        tf.keras.backend.clear_session()

    # Summary
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    # Show both optimized and default accuracies
    print("\nWith Optimized Thresholds:")
    metrics = ['accuracy', 'auc', 'sensitivity', 'specificity', 'precision', 'f1']
    for metric in metrics:
        vals = [r[metric] for r in all_results]
        mean_val = np.mean(vals)
        std_val = np.std(vals)
        min_val = np.min(vals)
        max_val = np.max(vals)
        print(f"  {metric.upper()}: {mean_val:.4f} ± {std_val:.4f} (min: {min_val:.4f}, max: {max_val:.4f})")

    print("\nWith Default Threshold (0.5):")
    vals_default = [r['accuracy_default'] for r in all_results]
    mean_default = np.mean(vals_default)
    std_default = np.std(vals_default)
    print(f"  ACCURACY: {mean_default:.4f} ± {std_default:.4f}")

    print("\nThreshold Statistics:")
    mean_threshold = np.mean(all_thresholds)
    std_threshold = np.std(all_thresholds)
    print(f"  Mean optimal threshold: {mean_threshold:.3f} ± {std_threshold:.3f}")
    print(f"  Threshold range: [{np.min(all_thresholds):.3f}, {np.max(all_thresholds):.3f}]")

    # Average improvement
    improvements = [r['accuracy'] - r['accuracy_default'] for r in all_results]
    mean_improvement = np.mean(improvements)
    print(f"\nAverage accuracy improvement: {mean_improvement:.4f}")

    # Count perfect folds
    perfect_folds = sum(1 for r in all_results if r['accuracy'] == 1.0)
    print(f"Perfect accuracy folds: {perfect_folds}/{n_splits}")

    # Final model training
    print("\n" + "=" * 60)
    print("TRAINING FINAL MODEL")
    print("=" * 60)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # Augment training data for final model
    if args.augment:
        X_train_aug, y_train_aug = augment_features(X_train, y_train)
        X_train = np.vstack([X_train, X_train_aug])
        y_train = np.hstack([y_train, y_train_aug])

    final_model = create_enhanced_residual_network_v2(X.shape[1], n_classes)

    if n_classes == 2:
        final_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.lr),
            loss=keras.losses.BinaryCrossentropy(label_smoothing=LABEL_SMOOTHING),
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
    else:
        final_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.lr),
            loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )

    sample_weights = compute_sample_weights(y_train)

    # Split training data to create a validation set for threshold optimization
    X_train_final, X_val_final, y_train_final, y_val_final = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    sample_weights_final = compute_sample_weights(y_train_final)

    final_checkpoint = f"{args.model_prefix}_final_best.h5"
    history = final_model.fit(
        X_train_final, y_train_final,
        validation_data=(X_val_final, y_val_final),
        epochs=args.epochs,
        batch_size=args.batch_size,
        sample_weight=sample_weights_final,
        callbacks=create_enhanced_callbacks(
            patience=args.patience,
            min_lr=args.min_lr,
            model_path=final_checkpoint,
            initial_lr=args.lr
        ),
        verbose=1
    )

    if os.path.exists(final_checkpoint):
        final_model.load_weights(final_checkpoint)

    # Find optimal threshold on validation set
    print("\nFinding optimal threshold on validation set...")
    y_val_pred_proba = final_model.predict(X_val_final, verbose=0)
    if y_val_pred_proba.ndim == 2 and y_val_pred_proba.shape[1] == 1:
        y_val_pred_proba = y_val_pred_proba.flatten()
    elif y_val_pred_proba.ndim == 2:
        y_val_pred_proba = y_val_pred_proba[:, 1]

    final_optimal_threshold, _ = find_optimal_threshold(
        y_val_final, y_val_pred_proba,
        metric=args.threshold_metric,
        verbose=True
    )

    # You can also use the mean of CV thresholds as an alternative
    cv_mean_threshold = mean_threshold
    print(f"\nAlternative: Mean CV threshold: {cv_mean_threshold:.3f}")
    print(f"Using validation-optimized threshold: {final_optimal_threshold:.3f}")

    print("\nFINAL MODEL PERFORMANCE ON TEST SET:")
    final_results = evaluate_model_v2(
        final_model, X_test, y_test,
        optimal_threshold=final_optimal_threshold,
        find_threshold=False  # Use the threshold we found on validation
    )

    # Also show what the optimal threshold would be on test set (for analysis only)
    print("\n(Analysis only - optimal threshold if computed on test set):")
    test_optimal_threshold, _ = find_optimal_threshold(
        y_test, final_results['y_pred_proba'],
        metric=args.threshold_metric,
        verbose=True
    )

    if final_results['accuracy'] == 1.0:
        print("\n*** ACHIEVED 100% ACCURACY ON TEST SET! ***")

    # Save the model and threshold
    final_model.save(f"{args.model_prefix}_final_model.h5")
    print(f"\nModel saved to '{args.model_prefix}_final_model.h5'")

    # Save the optimal threshold for future use
    threshold_info = {
        'final_optimal_threshold': final_optimal_threshold,
        'cv_mean_threshold': cv_mean_threshold,
        'cv_thresholds': all_thresholds,
        'threshold_metric': args.threshold_metric
    }
    np.savez(f"{args.model_prefix}_thresholds.npz", **threshold_info)
    print(f"Threshold info saved to '{args.model_prefix}_thresholds.npz'")

    # Plot training history
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(history.history.get('loss', []), label='Training Loss')
    plt.plot(history.history.get('val_loss', []), label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history.history.get('auc', []), label='Training AUC')
    plt.plot(history.history.get('val_auc', []), label='Validation AUC')
    plt.title('Model AUC')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(history.history.get('accuracy', []), label='Training Accuracy')
    plt.plot(history.history.get('val_accuracy', []), label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{args.model_prefix}_training_history.png')
    print(f"Training history saved to '{args.model_prefix}_training_history.png'")

    # Plot final threshold analysis
    if args.plot_threshold:
        fig = plot_threshold_analysis(y_test, final_results['y_pred_proba'], final_optimal_threshold)
        fig.savefig(f'{args.model_prefix}_final_threshold_analysis.png')
        plt.close(fig)
        print(f"Final threshold analysis saved to '{args.model_prefix}_final_threshold_analysis.png'")


    # ========== ADD THIS AT THE END OF main() ==========
    print("\n" + "=" * 60)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Log file saved to: {log_filename}")
    print("=" * 60)

    # Close the log file properly
    sys.stdout = tee.terminal  # Restore original stdout
    sys.stderr = tee.terminal  # Restore original stderr
    tee.close()
    # ========== END OF ADDITIONS ==========




if __name__ == "__main__":
    main()