# models/lstm_models.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pickle
import os
import json
import logging

logger = logging.getLogger(__name__)

class PracticeLSTM:
    """
    LSTM Model for Practice Mode - 12 features -> next difficulty
    """

    def __init__(self, sequence_length=10, n_features=12):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.training_history = []

    def build_model(self):
        """Build the LSTM model architecture"""
        model = Sequential([
            # First LSTM layer
            LSTM(64, return_sequences=True,
                 input_shape=(self.sequence_length, self.n_features),
                 dropout=0.2, recurrent_dropout=0.2),

            # Second LSTM layer
            LSTM(32, return_sequences=False,
                 dropout=0.2, recurrent_dropout=0.2),

            # Dense layers
            Dense(16, activation='relu'),
            Dropout(0.3),
            Dense(8, activation='relu'),
            Dense(1, activation='sigmoid')  # Output 0-1
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse']
        )

        self.model = model
        logger.info("Practice LSTM model built")
        return model

    def prepare_sequences(self, data, targets):
        """Prepare sequences for LSTM training"""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length])
        return np.array(X), np.array(y)

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=100, batch_size=32, model_path=None):
        """Train the model"""
        if self.model is None:
            self.build_model()

        # Scale features
        X_train_scaled = self.scaler_X.fit_transform(
            X_train.reshape(-1, self.n_features)
        ).reshape(X_train.shape)

        y_train_scaled = self.scaler_y.fit_transform(
            y_train.reshape(-1, 1)
        ).flatten()

        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler_X.transform(
                X_val.reshape(-1, self.n_features)
            ).reshape(X_val.shape)
            y_val_scaled = self.scaler_y.transform(
                y_val.reshape(-1, 1)
            ).flatten()
            validation_data = (X_val_scaled, y_val_scaled)

        # Callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=0.00001)
        ]

        if model_path:
            checkpoint = ModelCheckpoint(
                model_path, save_best_only=True, monitor='val_loss'
            )
            callbacks.append(checkpoint)

        # Train
        history = self.model.fit(
            X_train_scaled, y_train_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )

        self.training_history.append(history.history)
        logger.info(f"Practice model trained: {len(X_train)} sequences")

        return history

    def predict(self, X):
        """Predict next difficulty"""
        if self.model is None:
            raise ValueError("Model not trained")

        # Handle single sequence
        if len(X.shape) == 2:
            X = X.reshape(1, self.sequence_length, self.n_features)

        # Scale
        X_scaled = self.scaler_X.transform(
            X.reshape(-1, self.n_features)
        ).reshape(X.shape)

        # Predict
        pred_scaled = self.model.predict(X_scaled, verbose=0)
        pred = self.scaler_y.inverse_transform(pred_scaled)

        return pred.flatten()

    def save(self, directory):
        """Save model and scalers"""
        os.makedirs(directory, exist_ok=True)

        # Save model
        model_path = os.path.join(directory, 'practice_model.h5')
        self.model.save(model_path)

        # Save scalers
        with open(os.path.join(directory, 'practice_scaler_X.pkl'), 'wb') as f:
            pickle.dump(self.scaler_X, f)
        with open(os.path.join(directory, 'practice_scaler_y.pkl'), 'wb') as f:
            pickle.dump(self.scaler_y, f)

        # Save metadata
        metadata = {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'training_history': self.training_history
        }
        with open(os.path.join(directory, 'practice_metadata.json'), 'w') as f:
            json.dump(metadata, f)

        logger.info(f"Practice model saved to {directory}")

    def load(self, directory):
        """Load model and scalers"""
        model_path = os.path.join(directory, 'practice_model.h5')
        self.model = load_model(model_path)

        with open(os.path.join(directory, 'practice_scaler_X.pkl'), 'rb') as f:
            self.scaler_X = pickle.load(f)
        with open(os.path.join(directory, 'practice_scaler_y.pkl'), 'rb') as f:
            self.scaler_y = pickle.load(f)

        metadata_path = os.path.join(directory, 'practice_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.sequence_length = metadata.get('sequence_length', self.sequence_length)
                self.n_features = metadata.get('n_features', self.n_features)
                self.training_history = metadata.get('training_history', [])

        logger.info(f"Practice model loaded from {directory}")


class GlobalLSTM:
    """
    LSTM Model for Global Preparation - 12 session features -> readiness score
    """

    def __init__(self, sequence_length=5, n_features=12):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler_X = StandardScaler()  # Use StandardScaler for global features
        self.scaler_y = MinMaxScaler()
        self.training_history = []

    def build_model(self):
        """Build Bidirectional LSTM model"""
        model = Sequential([
            # Bidirectional LSTM
            Bidirectional(
                LSTM(128, return_sequences=True,
                     dropout=0.3, recurrent_dropout=0.3),
                input_shape=(self.sequence_length, self.n_features)
            ),

            # Second Bidirectional LSTM
            Bidirectional(
                LSTM(64, return_sequences=False,
                     dropout=0.3, recurrent_dropout=0.3)
            ),

            # Dense layers
            Dense(32, activation='relu'),
            Dropout(0.4),
            Dense(16, activation='relu'),
            Dropout(0.3),
            Dense(8, activation='relu'),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='mse',
            metrics=['mae', 'mse']
        )

        self.model = model
        logger.info("Global LSTM model built")
        return model

    def prepare_sequences(self, data, targets):
        """Prepare sequences for training"""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length])
        return np.array(X), np.array(y)

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=100, batch_size=16, model_path=None):
        """Train the model"""
        if self.model is None:
            self.build_model()

        # Scale features
        X_train_scaled = self.scaler_X.fit_transform(
            X_train.reshape(-1, self.n_features)
        ).reshape(X_train.shape)

        y_train_scaled = self.scaler_y.fit_transform(
            y_train.reshape(-1, 1)
        ).flatten()

        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler_X.transform(
                X_val.reshape(-1, self.n_features)
            ).reshape(X_val.shape)
            y_val_scaled = self.scaler_y.transform(
                y_val.reshape(-1, 1)
            ).flatten()
            validation_data = (X_val_scaled, y_val_scaled)

        # Callbacks
        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=7, min_lr=0.00001)
        ]

        if model_path:
            checkpoint = ModelCheckpoint(
                model_path, save_best_only=True, monitor='val_loss'
            )
            callbacks.append(checkpoint)

        # Train
        history = self.model.fit(
            X_train_scaled, y_train_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )

        self.training_history.append(history.history)
        logger.info(f"Global model trained: {len(X_train)} sequences")

        return history

    def predict(self, X):
        """Predict readiness score"""
        if self.model is None:
            raise ValueError("Model not trained")

        if len(X.shape) == 2:
            X = X.reshape(1, self.sequence_length, self.n_features)

        X_scaled = self.scaler_X.transform(
            X.reshape(-1, self.n_features)
        ).reshape(X.shape)

        pred_scaled = self.model.predict(X_scaled, verbose=0)
        pred = self.scaler_y.inverse_transform(pred_scaled)

        return pred.flatten()

    def save(self, directory):
        """Save model and scalers"""
        os.makedirs(directory, exist_ok=True)

        model_path = os.path.join(directory, 'global_model.h5')
        self.model.save(model_path)

        with open(os.path.join(directory, 'global_scaler_X.pkl'), 'wb') as f:
            pickle.dump(self.scaler_X, f)
        with open(os.path.join(directory, 'global_scaler_y.pkl'), 'wb') as f:
            pickle.dump(self.scaler_y, f)

        metadata = {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'training_history': self.training_history
        }
        with open(os.path.join(directory, 'global_metadata.json'), 'w') as f:
            json.dump(metadata, f)

        logger.info(f"Global model saved to {directory}")

    def load(self, directory):
        """Load model and scalers"""
        model_path = os.path.join(directory, 'global_model.h5')
        self.model = load_model(model_path)

        with open(os.path.join(directory, 'global_scaler_X.pkl'), 'rb') as f:
            self.scaler_X = pickle.load(f)
        with open(os.path.join(directory, 'global_scaler_y.pkl'), 'rb') as f:
            self.scaler_y = pickle.load(f)

        metadata_path = os.path.join(directory, 'global_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.sequence_length = metadata.get('sequence_length', self.sequence_length)
                self.n_features = metadata.get('n_features', self.n_features)
                self.training_history = metadata.get('training_history', [])

        logger.info(f"Global model loaded from {directory}")
        