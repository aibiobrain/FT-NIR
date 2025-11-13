import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, classification_report, 
                           confusion_matrix)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# Color theme
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#34495E', 
    'accent': '#3498DB',
    'success': '#27AE60',
    'warning': '#F39C12',
    'danger': '#E74C3C',
    'light': '#ECF0F1',
    'dark': '#2C3E50'
}

class HyperparameterOptimizer:
    """Hyperparameter optimization for neural networks"""
    
    def __init__(self, X_train, y_train, X_val, y_val):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_models = {}
        self.optimization_history = {}
    
    def optimize_cnn_hyperparameters(self, param_grid):
        """Optimize CNN hyperparameters using grid search"""
        print("Optimizing CNN hyperparameters...")
        
        best_score = 0
        best_params = None
        best_model = None
        
        for conv1_filters in param_grid['conv1_filters']:
            for conv2_filters in param_grid['conv2_filters']:
                for conv3_filters in param_grid['conv3_filters']:
                    for dropout_rate in param_grid['dropout_rate']:
                        for learning_rate in param_grid['learning_rate']:
                            
                            # Create model with current parameters
                            model = self._create_cnn_model_with_params(
                                self.X_train.shape[1:], self.y_train.shape[1],
                                conv1_filters, conv2_filters, conv3_filters, dropout_rate
                            )
                            
                            # Compile model
                            model.compile(
                                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                                loss='categorical_crossentropy',
                                metrics=['accuracy']
                            )
                            
                            # Train model
                            history = model.fit(
                                self.X_train, self.y_train,
                                batch_size=param_grid['batch_size'][0],
                                epochs=50,
                                validation_data=(self.X_val, self.y_val),
                                verbose=0
                            )
                            
                            # Get validation accuracy
                            val_accuracy = max(history.history['val_accuracy'])
                            
                            # Update best model
                            if val_accuracy > best_score:
                                best_score = val_accuracy
                                best_params = {
                                    'conv1_filters': conv1_filters,
                                    'conv2_filters': conv2_filters,
                                    'conv3_filters': conv3_filters,
                                    'dropout_rate': dropout_rate,
                                    'learning_rate': learning_rate
                                }
                                best_model = model
                                
                            print(f"Params: {conv1_filters}-{conv2_filters}-{conv3_filters}, "
                                  f"Dropout: {dropout_rate}, LR: {learning_rate}, "
                                  f"Val Acc: {val_accuracy:.4f}")
        
        self.best_models['cnn'] = best_model
        self.optimization_history['cnn'] = {
            'best_score': best_score,
            'best_params': best_params
        }
        
        print(f"Best CNN params: {best_params}")
        print(f"Best CNN validation accuracy: {best_score:.4f}")
        
        return best_model, best_params
    
    def optimize_transformer_hyperparameters(self, param_grid):
        """Optimize Transformer hyperparameters using grid search"""
        print("Optimizing Transformer hyperparameters...")
        
        best_score = 0
        best_params = None
        best_model = None
        
        for num_heads in param_grid['num_heads']:
            for ff_dim in param_grid['ff_dim']:
                for num_blocks in param_grid['num_blocks']:
                    for dropout_rate in param_grid['dropout_rate']:
                        for learning_rate in param_grid['learning_rate']:
                            
                            # Create model with current parameters
                            model = self._create_transformer_model_with_params(
                                self.X_train.shape[1:], self.y_train.shape[1],
                                num_heads, ff_dim, num_blocks, dropout_rate
                            )
                            
                            # Compile model
                            model.compile(
                                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                                loss='categorical_crossentropy',
                                metrics=['accuracy']
                            )
                            
                            # Train model
                            history = model.fit(
                                self.X_train, self.y_train,
                                batch_size=param_grid['batch_size'][0],
                                epochs=50,
                                validation_data=(self.X_val, self.y_val),
                                verbose=0
                            )
                            
                            # Get validation accuracy
                            val_accuracy = max(history.history['val_accuracy'])
                            
                            # Update best model
                            if val_accuracy > best_score:
                                best_score = val_accuracy
                                best_params = {
                                    'num_heads': num_heads,
                                    'ff_dim': ff_dim,
                                    'num_blocks': num_blocks,
                                    'dropout_rate': dropout_rate,
                                    'learning_rate': learning_rate
                                }
                                best_model = model
                                
                            print(f"Params: Heads-{num_heads}, Dim-{ff_dim}, Blocks-{num_blocks}, "
                                  f"Dropout-{dropout_rate}, LR-{learning_rate}, "
                                  f"Val Acc: {val_accuracy:.4f}")
        
        self.best_models['transformer'] = best_model
        self.optimization_history['transformer'] = {
            'best_score': best_score,
            'best_params': best_params
        }
        
        print(f"Best Transformer params: {best_params}")
        print(f"Best Transformer validation accuracy: {best_score:.4f}")
        
        return best_model, best_params
    
    def _create_cnn_model_with_params(self, input_shape, num_classes, conv1_filters, conv2_filters, conv3_filters, dropout_rate):
        """Create CNN model with specific parameters"""
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.Reshape((input_shape[0], 1)),
            
            layers.Conv1D(conv1_filters, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(dropout_rate),
            
            layers.Conv1D(conv2_filters, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(dropout_rate),
            
            layers.Conv1D(conv3_filters, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling1D(),
            layers.Dropout(dropout_rate * 1.5),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    def _create_transformer_model_with_params(self, input_shape, num_classes, num_heads, ff_dim, num_blocks, dropout_rate):
        """Create Transformer model with specific parameters"""
        inputs = layers.Input(shape=input_shape)
        
        x = layers.Reshape((input_shape[0], 1))(inputs)
        x = layers.Dense(ff_dim, activation="relu")(x)
        
        for _ in range(num_blocks):
            attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim // num_heads)(x, x)
            attn_output = layers.Dropout(dropout_rate)(attn_output)
            out1 = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
            
            ffn_output = layers.Dense(ff_dim, activation="relu")(out1)
            ffn_output = layers.Dense(ff_dim)(ffn_output)
            ffn_output = layers.Dropout(dropout_rate)(ffn_output)
            out2 = layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)
            
            x = out2
        
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(dropout_rate)(x)
        
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model

def load_and_analyze_data(data_path):
    """Load and analyze data"""
    print("Loading data...")
    df = pd.read_csv(data_path, header=0)
    
    print(f"Data shape: {df.shape}")
    print(f"Number of features: {len(df.columns) - 1}")
    print(f"Number of classes: {df['label'].nunique()}")
    print(f"Class distribution:\n{df['label'].value_counts().sort_index()}")
    
    return df

def create_visualizations(df):
    """Create data visualizations"""
    print("Creating data visualizations...")
    
    # Feature correlation heatmap
    plt.figure(figsize=(12, 10))
    correlation_matrix = df.drop('label', axis=1).corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0, 
                square=True, fmt='.3f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', color=COLORS['primary'])
    plt.tight_layout()
    plt.savefig('feature_correlation.pdf', dpi=600, bbox_inches='tight')
    plt.close()
    
    # Feature distributions
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    axes = axes.ravel()
    
    for i, col in enumerate(df.columns[:-1]):
        axes[i].hist(df[col], bins=30, alpha=0.7, color=COLORS['accent'], edgecolor='white')
        axes[i].set_title(f'Feature {col}', fontsize=12, fontweight='bold', color=COLORS['primary'])
        axes[i].set_xlabel('Value')
        axes[i].set_ylabel('Frequency')
        axes[i].grid(True, alpha=0.3)
    
    # Remove extra subplots
    for i in range(len(df.columns)-1, 12):
        fig.delaxes(axes[i])
    
    plt.suptitle('Feature Distribution Histograms', fontsize=18, fontweight='bold', color=COLORS['primary'])
    plt.tight_layout()
    plt.savefig('feature_distributions.pdf', dpi=600, bbox_inches='tight')
    plt.close()
    
    # Label distribution
    plt.figure(figsize=(10, 6))
    label_counts = df['label'].value_counts().sort_index()
    bars = plt.bar(range(len(label_counts)), label_counts.values, 
                   color=COLORS['accent'], alpha=0.8, edgecolor='white', linewidth=2)
    plt.xlabel('Class Label', fontsize=12, fontweight='bold')
    plt.ylabel('Sample Count', fontsize=12, fontweight='bold')
    plt.title('Label Distribution', fontsize=16, fontweight='bold', color=COLORS['primary'])
    plt.xticks(range(len(label_counts)), label_counts.index)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                 f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('label_distribution.pdf', dpi=600, bbox_inches='tight')
    plt.close()
    
    print("Data visualizations completed and saved")

def preprocess_data(df):
    """Preprocess data"""
    print("Preprocessing data...")
    
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Label vector shape: {y.shape}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # One-hot encode labels
    num_classes = len(np.unique(y))
    y_onehot = keras.utils.to_categorical(y, num_classes=num_classes)
    
    print(f"Number of classes: {num_classes}")
    print(f"One-hot label shape: {y_onehot.shape}")
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_onehot, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # Further split training set for validation
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=np.argmax(y_train, axis=1)
    )
    
    # Save data
    np.save('X_train.npy', X_train_final)
    np.save('X_val.npy', X_val)
    np.save('X_test.npy', X_test)
    np.save('y_train.npy', y_train_final)
    np.save('y_val.npy', y_val)
    np.save('y_test.npy', y_test)
    np.save('X_scaled.npy', X_scaled)
    np.save('y_onehot.npy', y_onehot)
    
    return X_train_final, X_val, X_test, y_train_final, y_val, y_test, num_classes

def train_models_with_optimization(X_train, X_val, y_train, y_val, num_classes, perform_optimization=True):
    """Train models with optional hyperparameter optimization"""
    print("Training models...")
    
    # Create optimizer
    optimizer = HyperparameterOptimizer(X_train, y_train, X_val, y_val)
    
    if perform_optimization:
        # Define parameter grids
        cnn_param_grid = {
            'conv1_filters': [32, 64, 128],
            'conv2_filters': [64, 128, 256],
            'conv3_filters': [128, 256, 512],
            'dropout_rate': [0.2, 0.3, 0.4],
            'learning_rate': [0.001, 0.0005, 0.0001],
            'batch_size': [16, 32]
        }
        
        transformer_param_grid = {
            'num_heads': [2, 4, 8],
            'ff_dim': [64, 128, 256],
            'num_blocks': [2, 3, 4],
            'dropout_rate': [0.1, 0.2, 0.3],
            'learning_rate': [0.001, 0.0005, 0.0001],
            'batch_size': [16, 32]
        }
        
        # Optimize hyperparameters
        cnn_model, cnn_best_params = optimizer.optimize_cnn_hyperparameters(cnn_param_grid)
        transformer_model, transformer_best_params = optimizer.optimize_transformer_hyperparameters(transformer_param_grid)
        
        # Train final models with best parameters
        print("Training final models with optimized parameters...")
        
        # CNN final training
        cnn_history = cnn_model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=100,
            validation_data=(X_val, y_val),
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
            ]
        )
        
        # Transformer final training
        transformer_history = transformer_model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=100,
            validation_data=(X_val, y_val),
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
            ]
        )
        
    else:
        # Use default models without optimization
        cnn_model = create_cnn_model((X_train.shape[1],), num_classes)
        transformer_model = create_transformer_model((X_train.shape[1],), num_classes)
        
        # Compile models
        cnn_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        transformer_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train models
        print("Training CNN model...")
        cnn_history = cnn_model.fit(
            X_train, y_train,
            batch_size=16,
            epochs=100,
            validation_data=(X_val, y_val),
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
            ]
        )
        
        print("Training Transformer model...")
        transformer_history = transformer_model.fit(
            X_train, y_train,
            batch_size=16,
            epochs=100,
            validation_data=(X_val, y_val),
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
                keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
            ]
        )
        
        cnn_best_params = None
        transformer_best_params = None
    
    return (cnn_model, transformer_model, cnn_history, transformer_history, 
            optimizer, cnn_best_params, transformer_best_params)

def create_cnn_model(input_shape, num_classes):
    """Create default CNN model"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Reshape((input_shape[0], 1)),
        
        layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),
        
        layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),
        
        layers.Conv1D(256, kernel_size=3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.4),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def create_transformer_model(input_shape, num_classes, num_heads=4, ff_dim=128, num_transformer_blocks=3):
    """Create default Transformer model"""
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Reshape((input_shape[0], 1))(inputs)
    x = layers.Dense(ff_dim, activation="relu")(x)
    
    for _ in range(num_transformer_blocks):
        attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim // num_heads)(x, x)
        attn_output = layers.Dropout(0.1)(attn_output)
        out1 = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
        
        ffn_output = layers.Dense(ff_dim, activation="relu")(out1)
        ffn_output = layers.Dense(ff_dim)(ffn_output)
        ffn_output = layers.Dropout(0.1)(ffn_output)
        out2 = layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)
        
        x = out2
    
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.1)(x)
    
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

def evaluate_models(cnn_model, transformer_model, X_test, y_test, num_classes):
    """Evaluate models"""
    print("Evaluating model performance...")
    
    # Predictions
    cnn_pred_proba = cnn_model.predict(X_test, verbose=0)
    transformer_pred_proba = transformer_model.predict(X_test, verbose=0)
    
    cnn_pred = np.argmax(cnn_pred_proba, axis=1)
    transformer_pred = np.argmax(transformer_pred_proba, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    def calculate_metrics(y_true, y_pred, y_pred_proba, num_classes):
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted')
        recall = recall_score(y_true, y_pred, average='weighted')
        f1 = f1_score(y_true, y_pred, average='weighted')
        
        if num_classes == 2:
            auc = roc_auc_score(y_true, y_pred_proba[:, 1])
        else:
            auc = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
        
        return {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1,
            'AUC': auc
        }
    
    cnn_metrics = calculate_metrics(y_true, cnn_pred, cnn_pred_proba, num_classes)
    transformer_metrics = calculate_metrics(y_true, transformer_pred, transformer_pred_proba, num_classes)
    
    print("=== CNN Model Evaluation Results ===")
    for metric, value in cnn_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    print("\n=== Transformer Model Evaluation Results ===")
    for metric, value in transformer_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    return cnn_metrics, transformer_metrics, cnn_pred, transformer_pred, y_true, cnn_pred_proba, transformer_pred_proba

def create_result_visualizations(cnn_history, transformer_history, cnn_metrics, transformer_metrics, 
                               cnn_pred, transformer_pred, y_true, optimizer=None):
    """Create result visualizations"""
    print("Creating result visualizations...")
    
    # Training curves
    plt.figure(figsize=(15, 10))
    
    # Loss curves
    plt.subplot(2, 2, 1)
    plt.plot(cnn_history.history['loss'], label='CNN Training Loss', color=COLORS['accent'], linewidth=2)
    plt.plot(cnn_history.history['val_loss'], label='CNN Validation Loss', color=COLORS['accent'], linestyle='--', linewidth=2)
    plt.plot(transformer_history.history['loss'], label='Transformer Training Loss', color=COLORS['success'], linewidth=2)
    plt.plot(transformer_history.history['val_loss'], label='Transformer Validation Loss', color=COLORS['success'], linestyle='--', linewidth=2)
    plt.title('Training Loss Curves Comparison', fontsize=14, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Accuracy curves
    plt.subplot(2, 2, 2)
    plt.plot(cnn_history.history['accuracy'], label='CNN Training Accuracy', color=COLORS['accent'], linewidth=2)
    plt.plot(cnn_history.history['val_accuracy'], label='CNN Validation Accuracy', color=COLORS['accent'], linestyle='--', linewidth=2)
    plt.plot(transformer_history.history['accuracy'], label='Transformer Training Accuracy', color=COLORS['success'], linewidth=2)
    plt.plot(transformer_history.history['val_accuracy'], label='Transformer Validation Accuracy', color=COLORS['success'], linestyle='--', linewidth=2)
    plt.title('Training Accuracy Curves Comparison', fontsize=14, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Performance comparison
    plt.subplot(2, 2, 3)
    metrics_names = list(cnn_metrics.keys())
    cnn_values = list(cnn_metrics.values())
    transformer_values = list(transformer_metrics.values())
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, cnn_values, width, label='CNN', color=COLORS['accent'], alpha=0.8)
    bars2 = plt.bar(x + width/2, transformer_values, width, label='Transformer', color=COLORS['success'], alpha=0.8)
    
    plt.title('Model Performance Metrics Comparison', fontsize=14, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Evaluation Metrics')
    plt.ylabel('Score')
    plt.xticks(x, metrics_names)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Confusion matrix
    plt.subplot(2, 2, 4)
    cnn_cm = confusion_matrix(y_true, cnn_pred)
    sns.heatmap(cnn_cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'shrink': 0.8})
    plt.title('CNN Confusion Matrix', fontsize=14, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig('model_comparison.pdf', dpi=600, bbox_inches='tight')
    plt.close()
    
    # Confusion matrices comparison
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    cnn_cm = confusion_matrix(y_true, cnn_pred)
    sns.heatmap(cnn_cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'shrink': 0.8})
    plt.title('CNN Confusion Matrix', fontsize=14, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    plt.subplot(1, 2, 2)
    transformer_cm = confusion_matrix(y_true, transformer_pred)
    sns.heatmap(transformer_cm, annot=True, fmt='d', cmap='Greens', cbar_kws={'shrink': 0.8})
    plt.title('Transformer Confusion Matrix', fontsize=14, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.pdf', dpi=600, bbox_inches='tight')
    plt.close()
    
    print("Result visualizations completed and saved")

def save_results(cnn_model, transformer_model, df, cnn_metrics, transformer_metrics, cnn_pred, transformer_pred, 
                y_true, cnn_pred_proba, transformer_pred_proba, cnn_history, transformer_history, optimizer=None):
    """Save all results"""
    print("Saving results...")
    
    import json
    
    # Save evaluation results
    evaluation_results = {
        'CNN': cnn_metrics,
        'Transformer': transformer_metrics
    }
    
    if optimizer and hasattr(optimizer, 'optimization_history'):
        evaluation_results['optimization_history'] = optimizer.optimization_history
    
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, ensure_ascii=False, indent=4)
    
    # Save raw data
    df.to_csv('CatBoost_Top10.csv', index=False, encoding='utf-8')
    
    # Save models
    try:
        cnn_model.save('cnn_model.h5')
        transformer_model.save('transformer_model.h5')
        print("Models saved successfully")
    except Exception as e:
        print(f"Model saving failed: {e}")
    
    # Save predictions
    np.save('cnn_predictions.npy', cnn_pred)
    np.save('transformer_predictions.npy', transformer_pred)
    np.save('cnn_prediction_proba.npy', cnn_pred_proba)
    np.save('transformer_prediction_proba.npy', transformer_pred_proba)
    
    # Create detailed evaluation report
    performance_df = pd.DataFrame({
        'Model': ['CNN', 'Transformer'],
        'Accuracy': [cnn_metrics['Accuracy'], transformer_metrics['Accuracy']],
        'Precision': [cnn_metrics['Precision'], transformer_metrics['Precision']],
        'Recall': [cnn_metrics['Recall'], transformer_metrics['Recall']],
        'F1_Score': [cnn_metrics['F1_Score'], transformer_metrics['F1_Score']],
        'AUC': [cnn_metrics['AUC'], transformer_metrics['AUC']],
        'Parameters': [160268, 300556],  # Model parameters
        'Training_Time_Epochs': [len(cnn_history.history['loss']), len(transformer_history.history['loss'])]
    })
    
    performance_df.to_csv('model_performance_comparison.csv', index=False, encoding='utf-8')
    
    # Create training history
    cnn_history_df = pd.DataFrame({
        'Epoch': range(1, len(cnn_history.history['loss']) + 1),
        'CNN_Train_Loss': cnn_history.history['loss'],
        'CNN_Val_Loss': cnn_history.history['val_loss'],
        'CNN_Train_Accuracy': cnn_history.history['accuracy'],
        'CNN_Val_Accuracy': cnn_history.history['val_accuracy']
    })
    
    transformer_history_df = pd.DataFrame({
        'Epoch': range(1, len(transformer_history.history['loss']) + 1),
        'Transformer_Train_Loss': transformer_history.history['loss'],
        'Transformer_Val_Loss': transformer_history.history['val_loss'],
        'Transformer_Train_Accuracy': transformer_history.history['accuracy'],
        'Transformer_Val_Accuracy': transformer_history.history['val_accuracy']
    })
    
    training_history_df = pd.merge(cnn_history_df, transformer_history_df, on='Epoch', how='outer')
    training_history_df.to_csv('training_history.csv', index=False, encoding='utf-8')
    
    # Create detailed prediction results
    test_results_df = pd.DataFrame({
        'Sample_Index': range(len(y_true)),
        'True_Label': y_true,
        'CNN_Prediction': cnn_pred,
        'Transformer_Prediction': transformer_pred,
        'CNN_Correct': (y_true == cnn_pred).astype(int),
        'Transformer_Correct': (y_true == transformer_pred).astype(int)
    })
    
    # Add prediction probabilities
    num_classes = len(np.unique(y_true))
    for i in range(num_classes):
        test_results_df[f'CNN_Proba_Class_{i}'] = cnn_pred_proba[:, i]
        test_results_df[f'Transformer_Proba_Class_{i}'] = transformer_pred_proba[:, i]
    
    test_results_df.to_csv('test_predictions_detailed.csv', index=False, encoding='utf-8')
    
    # Create confusion matrices
    cnn_cm = confusion_matrix(y_true, cnn_pred)
    transformer_cm = confusion_matrix(y_true, transformer_pred)
    
    cnn_cm_df = pd.DataFrame(cnn_cm, 
                            columns=[f'Predicted_{i}' for i in range(num_classes)],
                            index=[f'True_{i}' for i in range(num_classes)])
    cnn_cm_df.to_csv('cnn_confusion_matrix.csv', encoding='utf-8')
    
    transformer_cm_df = pd.DataFrame(transformer_cm, 
                                   columns=[f'Predicted_{i}' for i in range(num_classes)],
                                   index=[f'True_{i}' for i in range(num_classes)])
    transformer_cm_df.to_csv('transformer_confusion_matrix.csv', encoding='utf-8')
    
    print("All results saved successfully")

def main():
    """Main function"""
    print("=" * 80)
    print("Deep Learning Multi-class Classification Model Comparison Study")
    print("With Hyperparameter Optimization")
    print("=" * 80)
    
    # Check data file
    data_path = 'CatBoost_Top10.csv'
    if not os.path.exists(data_path):
        print(f"Error: Data file {data_path} not found")
        print("Please ensure the data file is in the current directory")
        return
    
    perform_optimization = 'yes'
    
    if perform_optimization:
        print("⚠️  Warning: Hyperparameter optimization may take several hours!")
        confirm = 'yes'
        if not confirm:
            perform_optimization = False
            print("Switching to default model training...")
    
    # Step 1: Load and analyze data
    df = load_and_analyze_data(data_path)
    
    # Step 2: Create visualizations
    create_visualizations(df)
    
    # Step 3: Preprocess data
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes = preprocess_data(df)
    
    # Step 4: Train models with optional optimization
    (cnn_model, transformer_model, cnn_history, transformer_history, 
     optimizer, cnn_best_params, transformer_best_params) = train_models_with_optimization(
        X_train, X_val, y_train, y_val, num_classes, perform_optimization
    )
    
    # Step 5: Evaluate models
    cnn_metrics, transformer_metrics, cnn_pred, transformer_pred, y_true, cnn_pred_proba, transformer_pred_proba = evaluate_models(
        cnn_model, transformer_model, X_test, y_test, num_classes
    )
    
    # Step 6: Create result visualizations
    create_result_visualizations(cnn_history, transformer_history, cnn_metrics, transformer_metrics, 
                               cnn_pred, transformer_pred, y_true, optimizer if perform_optimization else None)
    
    # Step 7: Save all results
    save_results(cnn_model, transformer_model, df, cnn_metrics, transformer_metrics, cnn_pred, transformer_pred, 
                y_true, cnn_pred_proba, transformer_pred_proba, cnn_history, transformer_history, 
                optimizer if perform_optimization else None)
    
    # Print classification reports
    print("\n=== CNN Model Classification Report ===")
    print(classification_report(y_true, cnn_pred))
    
    print("\n=== Transformer Model Classification Report ===")
    print(classification_report(y_true, transformer_pred))
    
    # Print optimization results
    if perform_optimization and optimizer:
        print("\n=== Hyperparameter Optimization Results ===")
        print(f"CNN Best Parameters: {cnn_best_params}")
        print(f"Transformer Best Parameters: {transformer_best_params}")
    
    print("\n" + "=" * 80)
    print("Experiment completed successfully!")
    print("All result files have been saved to the current directory")
    print("=" * 80)

if __name__ == "__main__":
    main()
