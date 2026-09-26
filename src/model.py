"""
Machine Learning Application for Environmental Monitoring using Artificial Neural Network (ANN)
SAIA 2113 Machine Learning Coursework
Faculty of Artificial Intelligence, Universiti Teknologi Malaysia (UTM)
Author: Ahmad Irfan Johan Bin Mazlan (A24AI0008)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def create_ann_model(input_dim: int, learning_rate: float = 0.001) -> keras.Model:
    """
    Constructs an Artificial Neural Network for environmental sensor classification.
    Features: Dense layers with ReLU, Dropout for regularization, and Sigmoid output.
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation='relu', name="hidden_layer_1"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu', name="hidden_layer_2"),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu', name="hidden_layer_3"),
        layers.Dense(1, activation='sigmoid', name="output_layer")
    ])

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    return model

def preprocess_sensor_data(df: pd.DataFrame, target_col: str):
    """
    Preprocess UCI Air Quality sensor data:
    - Handle missing values (-200 sensor error flags in UCI dataset)
    - Feature scaling using StandardScaler
    - 70/15/15 stratified train-val-test split
    """
    # Replace UCI sensor missing flags (-200) with NaN and impute median
    df_cleaned = df.replace(-200, np.nan)
    df_cleaned = df_cleaned.fillna(df_cleaned.median(numeric_only=True))

    X = df_cleaned.drop(columns=[target_col]).values
    y = df_cleaned[target_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler
