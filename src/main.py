# =========================================================================================
# FINAL PROJECT: HYBRID APPROACH FOR IMAGE CLASSIFICATION
#
# Description: This code implements and compares three different methodologies for
# image classification:
#   1. Traditional Method: HOG (Histogram of Oriented Gradients) features with SVM
#   2. Deep Learning Method: Simple Convolutional Neural Network (CNN)
#   3. Proposed Hybrid Method: CNN and HOG features combined with XGBoost classifier
#
# Datasets: CIFAR-10, CIFAR-100, Fashion-MNIST
# Author: [Your Name] - Computer Engineering Master's Student
# =========================================================================================

# --- 1. IMPORTING REQUIRED LIBRARIES ---
print("1. Importing libraries...")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
import os
import warnings
warnings.filterwarnings('ignore')

# TensorFlow and Keras
import tensorflow as tf
from tensorflow.keras.datasets import cifar10, cifar100, fashion_mnist
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical

# Scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

# Scikit-image
from skimage.feature import hog
from skimage.color import rgb2gray
from skimage.transform import resize

# XGBoost
import xgboost as xgb

# Set up project structure
try:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    PROJECT_ROOT = os.getcwd()

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
TABLES_DIR = os.path.join(OUTPUT_DIR, 'tables')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

# Create directories
for directory in [OUTPUT_DIR, PLOTS_DIR, TABLES_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# --- 2. CONFIGURATION AND PARAMETERS ---
print("2. Setting up parameters...")

# Dataset configurations
DATASET_CONFIGS = {
    'CIFAR-10': {
        'num_classes': 10,
        'img_shape': (32, 32, 3),
        'class_names': ['airplane', 'automobile', 'bird', 'cat', 'deer',
                        'dog', 'frog', 'horse', 'ship', 'truck'],
        'load_function': cifar10.load_data,
        'color': True
    },
    'CIFAR-100': {
        'num_classes': 100,
        'img_shape': (32, 32, 3),
        'class_names': [f'class_{i}' for i in range(100)],  # Simplified for 100 classes
        'load_function': cifar100.load_data,
        'color': True
    },
    'Fashion-MNIST': {
        'num_classes': 10,
        'img_shape': (28, 28, 3),
        'class_names': ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'],
        'load_function': fashion_mnist.load_data,
        'color': False
    }
}

# Training parameters
EPOCHS = 20
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.1

TRAINING_DATA_LIMIT = 50000

# --- 3. UTILITY FUNCTIONS ---
def save_plot(filename: str, subdir: str = 'plots'):
    """Save current matplotlib plot to specified subdirectory."""
    try:
        output_path = os.path.join(OUTPUT_DIR, subdir, filename)
        plt.savefig(output_path, bbox_inches='tight', dpi=300, facecolor='white')
        print(f"   Plot saved: {filename}")
    except Exception as e:
        print(f"   Error saving plot '{filename}': {e}")
    finally:
        plt.close()

def save_results_table(results_df, filename: str):
    """Save results DataFrame as CSV and LaTeX table."""
    try:
        # Save as CSV
        csv_path = os.path.join(TABLES_DIR, f"{filename}.csv")
        results_df.to_csv(csv_path, index=False)

        # Save as LaTeX
        latex_path = os.path.join(TABLES_DIR, f"{filename}.tex")
        results_df.to_latex(latex_path, index=False, float_format="%.4f")

        print(f"   Results table saved: {filename}.csv")
    except Exception as e:
        print(f"   Error saving table '{filename}': {e}")

def create_comprehensive_report(all_results):
    """Create a comprehensive report of all experiments."""
    report_path = os.path.join(REPORTS_DIR, 'experiment_report.txt')

    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("HYBRID IMAGE CLASSIFICATION - COMPREHENSIVE EXPERIMENT REPORT\n")
        f.write("="*80 + "\n\n")

        f.write("METHODOLOGY:\n")
        f.write("1. Traditional Method: HOG features + SVM classifier\n")
        f.write("2. Deep Learning Method: Convolutional Neural Network (CNN)\n")
        f.write("3. Proposed Hybrid Method: CNN+HOG features + XGBoost classifier\n\n")

        f.write("DATASETS EVALUATED:\n")
        for dataset in DATASET_CONFIGS.keys():
            config = DATASET_CONFIGS[dataset]
            f.write(f"- {dataset}: {config['num_classes']} classes, ")
            f.write(f"Image size: {config['img_shape']}\n")

        f.write("\nRESULTS SUMMARY:\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Dataset':<15} {'Method':<25} {'Accuracy':<10} {'F1-Score':<10}\n")
        f.write("-" * 60 + "\n")

        for _, row in all_results.iterrows():
            f.write(f"{row['Dataset']:<15} {row['Method']:<25} ")
            f.write(f"{row['Accuracy']:<10.4f} {row['F1-Score']:<10.4f}\n")

        f.write("\nKEY FINDINGS:\n")
        # Group by dataset and find best method
        for dataset in all_results['Dataset'].unique():
            dataset_results = all_results[all_results['Dataset'] == dataset]
            best_method = dataset_results.loc[dataset_results['Accuracy'].idxmax(), 'Method']
            best_acc = dataset_results['Accuracy'].max()
            f.write(f"- {dataset}: Best method is {best_method} with {best_acc:.4f} accuracy\n")

    print(f"   Comprehensive report saved: experiment_report.txt")

# --- 4. DATA LOADING AND PREPROCESSING ---
def load_and_preprocess_data(dataset_name):
    """Load and preprocess dataset based on dataset name."""
    print(f"\n   Loading and preprocessing {dataset_name} dataset...")

    config = DATASET_CONFIGS[dataset_name]
    (x_train, y_train), (x_test, y_test) = config['load_function']()

    if TRAINING_DATA_LIMIT is not None and len(x_train) > TRAINING_DATA_LIMIT:
        print(f"      Limiting training data to first {TRAINING_DATA_LIMIT} samples.")
        x_train = x_train[:TRAINING_DATA_LIMIT]
        y_train = y_train[:TRAINING_DATA_LIMIT]

    # Handle Fashion-MNIST (grayscale to RGB for consistency)
    if dataset_name == 'Fashion-MNIST':
        x_train = np.expand_dims(x_train, axis=-1)
        x_test = np.expand_dims(x_test, axis=-1)
        # Convert to RGB for HOG feature consistency
        x_train = np.repeat(x_train, 3, axis=-1)
        x_test = np.repeat(x_test, 3, axis=-1)

    # Normalize pixel values to 0-1 range
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Convert labels to one-hot encoding
    y_train_one_hot = to_categorical(y_train, config['num_classes'])
    y_test_one_hot = to_categorical(y_test, config['num_classes'])

    # Keep original labels for SVM and XGBoost
    y_train_labels = y_train.flatten()
    y_test_labels = y_test.flatten()

    print(f"      Training data shape: {x_train.shape}")
    print(f"      Test data shape: {x_test.shape}")
    print(f"      Number of classes: {config['num_classes']}")

    return (x_train, y_train_one_hot, y_train_labels), (x_test, y_test_one_hot, y_test_labels)

# --- 5. VISUALIZATION FUNCTIONS ---
def plot_confusion_matrix(y_true, y_pred, model_name, dataset_name, class_names):
    """Create and save confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)

    # For datasets with many classes, show simplified version
    if len(class_names) > 20:
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', cbar=True)
        plt.title(f'{model_name} - {dataset_name}\nConfusion Matrix (Simplified)')
    else:
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names[:len(np.unique(y_true))],
                    yticklabels=class_names[:len(np.unique(y_true))])
        plt.title(f'{model_name} - {dataset_name}\nConfusion Matrix')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.tight_layout()

    filename = f'{dataset_name}_{model_name}_confusion_matrix.png'.replace(' ', '_').replace('-', '_').lower()
    save_plot(filename)

def plot_training_history(history, model_name, dataset_name):
    """Plot and save training history for CNN models."""
    plt.figure(figsize=(15, 5))

    # Accuracy plot
    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title(f'{model_name} - {dataset_name}\nAccuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Loss plot
    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title(f'{model_name} - {dataset_name}\nLoss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Learning rate plot (if available)
    plt.subplot(1, 3, 3)
    if 'lr' in history.history:
        plt.plot(history.history['lr'], linewidth=2)
        plt.title('Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.yscale('log')
    else:
        plt.text(0.5, 0.5, 'Learning Rate\nNot Recorded',
                 ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Learning Rate')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    filename = f'{dataset_name}_{model_name}_training_history.png'.replace(' ', '_').replace('-', '_').lower()
    save_plot(filename)

def extract_hog_features(images, dataset_name):
    """Extract HOG features from images."""
    hog_features = []
    print(f"      Extracting HOG features for {dataset_name}...")

    for image in tqdm(images, desc="HOG extraction"):
        # Convert to grayscale
        if len(image.shape) == 3:
            gray_image = rgb2gray(image)
        else:
            gray_image = image

        # Extract HOG features
        features = hog(gray_image, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False)
        hog_features.append(features)

    return np.array(hog_features)

# --- 6. MODEL IMPLEMENTATIONS ---
def create_cnn_model(input_shape, num_classes):
    """Create CNN model adapted for different input shapes."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        Flatten(),
        Dense(256, activation='relu', name='feature_layer'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax', name='classification_layer')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def run_svm_hog_method(x_train, y_train_labels, x_test, y_test_labels, dataset_name, class_names):
    """Run traditional HOG + SVM method."""
    print(f"\n   Running HOG + SVM for {dataset_name}...")

    # Extract HOG features
    hog_train_features = extract_hog_features(x_train, dataset_name)
    hog_test_features = extract_hog_features(x_test, dataset_name)

    # Scale features
    scaler = StandardScaler()
    hog_train_scaled = scaler.fit_transform(hog_train_features)
    hog_test_scaled = scaler.transform(hog_test_features)

    # Train SVM
    print(f"      Training SVM model...")
    start_time = time.time()
    svm_model = SVC(kernel='rbf', C=10, gamma='auto', probability=True, random_state=42)
    svm_model.fit(hog_train_scaled, y_train_labels[:len(hog_train_scaled)])
    training_time = time.time() - start_time

    # Test SVM
    y_pred = svm_model.predict(hog_test_scaled)

    # Calculate metrics
    accuracy = accuracy_score(y_test_labels[:len(hog_test_scaled)], y_pred)
    f1 = f1_score(y_test_labels[:len(hog_test_scaled)], y_pred, average='weighted')
    precision = precision_score(y_test_labels[:len(hog_test_scaled)], y_pred, average='weighted')
    recall = recall_score(y_test_labels[:len(hog_test_scaled)], y_pred, average='weighted')

    print(f"      HOG + SVM Results - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

    # Create confusion matrix
    plot_confusion_matrix(y_test_labels[:len(hog_test_scaled)], y_pred,
                          "HOG + SVM", dataset_name, class_names)

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'training_time': training_time
    }

def run_cnn_method(x_train, y_train_one_hot, x_test, y_test_one_hot, y_test_labels,
                   dataset_name, config):
    """Run CNN method."""
    print(f"\n   Running CNN for {dataset_name}...")

    # Create and compile model
    cnn_model = create_cnn_model(config['img_shape'], config['num_classes'])

    # Train model
    print(f"      Training CNN model...")
    start_time = time.time()
    history = cnn_model.fit(x_train, y_train_one_hot,
                            epochs=EPOCHS,
                            batch_size=BATCH_SIZE,
                            validation_split=VALIDATION_SPLIT,
                            verbose=1)
    training_time = time.time() - start_time

    # Plot training history
    plot_training_history(history, "CNN", dataset_name)

    # Evaluate model
    loss, accuracy = cnn_model.evaluate(x_test, y_test_one_hot, verbose=0)
    y_pred_probs = cnn_model.predict(x_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)

    # Calculate metrics
    f1 = f1_score(y_test_labels, y_pred_classes, average='weighted')
    precision = precision_score(y_test_labels, y_pred_classes, average='weighted')
    recall = recall_score(y_test_labels, y_pred_classes, average='weighted')

    print(f"      CNN Results - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

    # Create confusion matrix
    plot_confusion_matrix(y_test_labels, y_pred_classes, "CNN", dataset_name, config['class_names'])

    return {
        'model': cnn_model,
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'training_time': training_time
    }

def run_hybrid_method(cnn_model, x_train, y_train_labels, x_test, y_test_labels,
                      dataset_name, class_names):
    """Run proposed hybrid method (CNN + HOG + XGBoost)."""
    print(f"\n   Running Hybrid Method for {dataset_name}...")

    # Extract CNN features
    feature_extractor = Model(inputs=cnn_model.input,
                              outputs=cnn_model.get_layer('feature_layer').output)

    print(f"      Extracting CNN features...")
    cnn_train_features = feature_extractor.predict(x_train)
    cnn_test_features = feature_extractor.predict(x_test)

    # Extract HOG features
    hog_train_features = extract_hog_features(x_train, dataset_name)
    hog_test_features = extract_hog_features(x_test, dataset_name)

    # Combine features
    print(f"      Combining features...")
    # Match the minimum length to handle sampling
    min_train_len = min(len(cnn_train_features), len(hog_train_features))
    min_test_len = min(len(cnn_test_features), len(hog_test_features))

    hybrid_train_features = np.hstack((cnn_train_features[:min_train_len],
                                       hog_train_features[:min_train_len]))
    hybrid_test_features = np.hstack((cnn_test_features[:min_test_len],
                                      hog_test_features[:min_test_len]))

    # Train XGBoost
    print(f"      Training XGBoost model...")
    start_time = time.time()
    xgb_model = xgb.XGBClassifier(objective='multi:softmax',
                                  num_class=len(np.unique(y_train_labels)),
                                  use_label_encoder=False,
                                  eval_metric='mlogloss',
                                  random_state=42,
                                  n_estimators=100)
    xgb_model.fit(hybrid_train_features, y_train_labels[:min_train_len])
    training_time = time.time() - start_time

    # Test model
    y_pred = xgb_model.predict(hybrid_test_features)

    # Calculate metrics
    accuracy = accuracy_score(y_test_labels[:min_test_len], y_pred)
    f1 = f1_score(y_test_labels[:min_test_len], y_pred, average='weighted')
    precision = precision_score(y_test_labels[:min_test_len], y_pred, average='weighted')
    recall = recall_score(y_test_labels[:min_test_len], y_pred, average='weighted')

    print(f"      Hybrid Results - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

    # Create confusion matrix
    plot_confusion_matrix(y_test_labels[:min_test_len], y_pred,
                          "Hybrid Method", dataset_name, class_names)

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'training_time': training_time
    }

# --- 7. MAIN EXECUTION ---
def main():
    """Main execution function."""
    print("="*80)
    print("HYBRID IMAGE CLASSIFICATION - COMPREHENSIVE EVALUATION")
    print("="*80)

    all_results = []

    # Run experiments on all datasets
    for dataset_name, config in DATASET_CONFIGS.items():
        print(f"\n{'='*20} PROCESSING {dataset_name} {'='*20}")

        # Load data
        (x_train, y_train_one_hot, y_train_labels), (x_test, y_test_one_hot, y_test_labels) = \
            load_and_preprocess_data(dataset_name)

        # Method 1: HOG + SVM
        print(f"\n--- Method 1: Traditional (HOG + SVM) ---")
        svm_results = run_svm_hog_method(x_train, y_train_labels, x_test, y_test_labels,
                                         dataset_name, config['class_names'])
        all_results.append({
            'Dataset': dataset_name,
            'Method': 'HOG + SVM',
            'Accuracy': svm_results['accuracy'],
            'F1-Score': svm_results['f1_score'],
            'Precision': svm_results['precision'],
            'Recall': svm_results['recall'],
            'Training Time (s)': svm_results['training_time']
        })

        # Method 2: CNN
        print(f"\n--- Method 2: Deep Learning (CNN) ---")
        cnn_results = run_cnn_method(x_train, y_train_one_hot, x_test, y_test_one_hot,
                                     y_test_labels, dataset_name, config)
        all_results.append({
            'Dataset': dataset_name,
            'Method': 'CNN',
            'Accuracy': cnn_results['accuracy'],
            'F1-Score': cnn_results['f1_score'],
            'Precision': cnn_results['precision'],
            'Recall': cnn_results['recall'],
            'Training Time (s)': cnn_results['training_time']
        })

        # Method 3: Hybrid
        print(f"\n--- Method 3: Proposed Hybrid (CNN + HOG + XGBoost) ---")
        hybrid_results = run_hybrid_method(cnn_results['model'], x_train, y_train_labels,
                                           x_test, y_test_labels, dataset_name, config['class_names'])
        all_results.append({
            'Dataset': dataset_name,
            'Method': 'Hybrid (CNN+HOG+XGBoost)',
            'Accuracy': hybrid_results['accuracy'],
            'F1-Score': hybrid_results['f1_score'],
            'Precision': hybrid_results['precision'],
            'Recall': hybrid_results['recall'],
            'Training Time (s)': hybrid_results['training_time']
        })

    # --- 8. COMPREHENSIVE RESULTS ANALYSIS ---
    print("\n" + "="*80)
    print("COMPREHENSIVE RESULTS ANALYSIS")
    print("="*80)

    results_df = pd.DataFrame(all_results)

    # Save results table
    save_results_table(results_df, 'comprehensive_results')

    # Print results table
    print("\nDetailed Results:")
    print(results_df.to_string(index=False, float_format='%.4f'))

    # Create comprehensive visualizations
    create_comprehensive_visualizations(results_df)

    # Generate comprehensive report
    create_comprehensive_report(results_df)

    print(f"\n{'='*80}")
    print("PROJECT SUCCESSFULLY COMPLETED!")
    print("All results, plots, and reports have been saved to the 'outputs' directory.")
    print(f"{'='*80}")

def create_comprehensive_visualizations(results_df):
    """Create comprehensive visualizations for all results."""

    # 1. Accuracy comparison across datasets and methods
    plt.figure(figsize=(15, 8))

    # Grouped bar plot
    datasets = results_df['Dataset'].unique()
    methods = results_df['Method'].unique()

    x = np.arange(len(datasets))
    width = 0.25

    for i, method in enumerate(methods):
        method_data = []
        for dataset in datasets:
            acc = results_df[(results_df['Dataset'] == dataset) &
                             (results_df['Method'] == method)]['Accuracy'].values[0]
            method_data.append(acc)

        plt.bar(x + i*width, method_data, width, label=method, alpha=0.8)

        # Add value labels on bars
        for j, v in enumerate(method_data):
            plt.text(x[j] + i*width, v + 0.01, f'{v:.3f}',
                     ha='center', va='bottom', fontweight='bold', fontsize=9)

    plt.xlabel('Datasets', fontweight='bold')
    plt.ylabel('Accuracy', fontweight='bold')
    plt.title('Accuracy Comparison Across Datasets and Methods', fontweight='bold', fontsize=14)
    plt.xticks(x + width, datasets)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.1)
    plt.tight_layout()
    save_plot('comprehensive_accuracy_comparison.png')

    # 2. Performance metrics heatmap
    plt.figure(figsize=(12, 8))

    # Prepare data for heatmap
    metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
    heatmap_data = []
    labels = []

    for _, row in results_df.iterrows():
        heatmap_data.append([row['Accuracy'], row['F1-Score'], row['Precision'], row['Recall']])
        labels.append(f"{row['Dataset']}\n{row['Method']}")

    heatmap_data = np.array(heatmap_data)

    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=metrics, yticklabels=labels, cbar_kws={'label': 'Score'})
    plt.title('Performance Metrics Heatmap', fontweight='bold', fontsize=14)
    plt.tight_layout()
    save_plot('performance_metrics_heatmap.png')

    # 3. Training time comparison
    plt.figure(figsize=(12, 6))

    for i, method in enumerate(methods):
        method_times = []
        for dataset in datasets:
            time_val = results_df[(results_df['Dataset'] == dataset) &
                                  (results_df['Method'] == method)]['Training Time (s)'].values[0]
            method_times.append(time_val)

        plt.bar(x + i*width, method_times, width, label=method, alpha=0.8)

        # Add value labels
        for j, v in enumerate(method_times):
            plt.text(x[j] + i*width, v + max(method_times)*0.01, f'{v:.1f}s',
                     ha='center', va='bottom', fontweight='bold', fontsize=9)

    plt.xlabel('Datasets', fontweight='bold')
    plt.ylabel('Training Time (seconds)', fontweight='bold')
    plt.title('Training Time Comparison', fontweight='bold', fontsize=14)
    plt.xticks(x + width, datasets)
    plt.legend()
    plt.yscale('log')  # Log scale for better visualization
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_plot('training_time_comparison.png')

    # 4. Method ranking across datasets
    plt.figure(figsize=(10, 6))

    ranking_data = []
    for dataset in datasets:
        dataset_results = results_df[results_df['Dataset'] == dataset].copy()
        dataset_results = dataset_results.sort_values('Accuracy', ascending=False)
        ranking_data.append(dataset_results['Method'].tolist())

    # Create ranking visualization
    colors = ['gold', 'silver', '#CD7F32']  # Gold, Silver, Bronze
    for i, dataset in enumerate(datasets):
        for j, method in enumerate(ranking_data[i]):
            plt.scatter(i, j, s=200, c=colors[j] if j < 3 else 'gray', alpha=0.7)
            plt.text(i, j, method.replace(' ', '\n'), ha='center', va='center',
                     fontsize=8, fontweight='bold')

    plt.xlabel('Datasets', fontweight='bold')
    plt.ylabel('Ranking (0=Best)', fontweight='bold')
    plt.title('Method Ranking by Accuracy Across Datasets', fontweight='bold', fontsize=14)
    plt.xticks(range(len(datasets)), datasets)
    plt.yticks(range(len(methods)), [f'{i+1}' for i in range(len(methods))])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_plot('method_ranking.png')

if __name__ == '__main__':
    main()