# models/lstm_models.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pickle
import os
import json
import logging
from datetime import datetime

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
        self.built = False

    def build_model(self):
        """Build the LSTM model architecture"""
        model = Sequential([
            # First LSTM layer with return sequences
            LSTM(64, return_sequences=True,
                 input_shape=(self.sequence_length, self.n_features),
                 dropout=0.2, recurrent_dropout=0.2,
                 kernel_initializer='he_normal'),

            # Second LSTM layer
            LSTM(32, return_sequences=False,
                 dropout=0.2, recurrent_dropout=0.2,
                 kernel_initializer='he_normal'),

            # Dense layers with batch normalization
            Dense(16, activation='relu', kernel_initializer='he_normal'),
            Dropout(0.3),
            Dense(8, activation='relu', kernel_initializer='he_normal'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')  # Output 0-1
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001, clipnorm=1.0),
            loss='mse',
            metrics=['mae', 'mse']
        )

        self.model = model
        self.built = True
        logger.info(f" Practice LSTM model built: {self.sequence_length} seq length, {self.n_features} features")
        return model

    def prepare_sequences(self, data, targets):
        """Prepare sequences for LSTM training"""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length])

        if not X:
            logger.warning("No sequences created - insufficient data")
            return np.array([]), np.array([])

        return np.array(X), np.array(y)

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=100, batch_size=32, model_path=None, verbose=1):
        """Train the model"""
        if self.model is None:
            self.build_model()

        # Reshape if needed
        if len(X_train.shape) == 2:
            X_train = X_train.reshape(-1, self.sequence_length, self.n_features)

        # Scale features
        original_shape = X_train.shape
        X_train_scaled = self.scaler_X.fit_transform(
            X_train.reshape(-1, self.n_features)
        ).reshape(original_shape)

        y_train_scaled = self.scaler_y.fit_transform(
            y_train.reshape(-1, 1)
        ).flatten()

        validation_data = None
        if X_val is not None and y_val is not None:
            if len(X_val.shape) == 2:
                X_val = X_val.reshape(-1, self.sequence_length, self.n_features)

            X_val_scaled = self.scaler_X.transform(
                X_val.reshape(-1, self.n_features)
            ).reshape(X_val.shape)
            y_val_scaled = self.scaler_y.transform(
                y_val.reshape(-1, 1)
            ).flatten()
            validation_data = (X_val_scaled, y_val_scaled)

        # Callbacks
        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True, monitor='val_loss' if validation_data else 'loss'),
            ReduceLROnPlateau(factor=0.5, patience=7, min_lr=0.00001, monitor='val_loss' if validation_data else 'loss')
        ]

        if model_path:
            checkpoint = ModelCheckpoint(
                model_path,
                save_best_only=True,
                monitor='val_loss' if validation_data else 'loss',
                mode='min'
            )
            callbacks.append(checkpoint)

        # Train
        history = self.model.fit(
            X_train_scaled, y_train_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )

        # Store history
        history_dict = {
            'timestamp': datetime.now().isoformat(),
            'epochs_completed': len(history.history['loss']),
            'final_loss': float(history.history['loss'][-1]),
            'final_mae': float(history.history['mae'][-1]) if 'mae' in history.history else None,
            'samples': len(X_train)
        }

        if validation_data:
            history_dict['final_val_loss'] = float(history.history['val_loss'][-1])
            history_dict['final_val_mae'] = float(history.history['val_mae'][-1]) if 'val_mae' in history.history else None

        self.training_history.append(history_dict)

        logger.info(f" Practice model trained: {len(X_train)} sequences, loss: {history_dict['final_loss']:.4f}")
        return history

    def predict(self, X):
        """Predict next difficulty"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")

        # Handle different input shapes
        if len(X.shape) == 2:
            if X.shape[0] == self.sequence_length and X.shape[1] == self.n_features:
                X = X.reshape(1, self.sequence_length, self.n_features)
            else:
                raise ValueError(f"Expected 3D input (batch, seq_len, features) or 2D (seq_len, features). Got {X.shape}")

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
            'training_history': self.training_history,
            'last_saved': datetime.now().isoformat(),
            'model_type': 'practice'
        }
        with open(os.path.join(directory, 'practice_metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f" Practice model saved to {directory}")

    def load(self, directory):
        """Load model and scalers"""
        model_path = os.path.join(directory, 'practice_model.h5')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model = load_model(model_path)
        self.built = True

        # Load scalers
        with open(os.path.join(directory, 'practice_scaler_X.pkl'), 'rb') as f:
            self.scaler_X = pickle.load(f)
        with open(os.path.join(directory, 'practice_scaler_y.pkl'), 'rb') as f:
            self.scaler_y = pickle.load(f)

        # Load metadata
        metadata_path = os.path.join(directory, 'practice_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.sequence_length = metadata.get('sequence_length', self.sequence_length)
                self.n_features = metadata.get('n_features', self.n_features)
                self.training_history = metadata.get('training_history', [])

        logger.info(f" Practice model loaded from {directory}")
        return self

    def get_summary(self):
        """Get model summary"""
        if self.model is None:
            return {"error": "Model not built"}

        return {
            'type': 'practice',
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'total_params': self.model.count_params(),
            'trainable_params': sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]),
            'built': self.built,
            'training_sessions': len(self.training_history),
            'last_trained': self.training_history[-1]['timestamp'] if self.training_history else None
        }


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
        self.built = False

    def build_model(self):
        """Build Bidirectional LSTM model"""
        model = Sequential([
            # Bidirectional LSTM
            Bidirectional(
                LSTM(128, return_sequences=True,
                     dropout=0.3, recurrent_dropout=0.3,
                     kernel_initializer='he_normal'),
                input_shape=(self.sequence_length, self.n_features)
            ),

            # Second Bidirectional LSTM
            Bidirectional(
                LSTM(64, return_sequences=False,
                     dropout=0.3, recurrent_dropout=0.3,
                     kernel_initializer='he_normal')
            ),

            # Dense layers
            Dense(32, activation='relu', kernel_initializer='he_normal'),
            Dropout(0.4),
            Dense(16, activation='relu', kernel_initializer='he_normal'),
            Dropout(0.3),
            Dense(8, activation='relu', kernel_initializer='he_normal'),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.0005, clipnorm=1.0),
            loss='mse',
            metrics=['mae', 'mse']
        )

        self.model = model
        self.built = True
        logger.info(f" Global LSTM model built: {self.sequence_length} seq length, {self.n_features} features")
        return model

    def prepare_sequences(self, data, targets):
        """Prepare sequences for training"""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(targets[i + self.sequence_length])

        if not X:
            logger.warning("No sequences created - insufficient data")
            return np.array([]), np.array([])

        return np.array(X), np.array(y)

    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=100, batch_size=16, model_path=None, verbose=1):
        """Train the model"""
        if self.model is None:
            self.build_model()

        # Reshape if needed
        if len(X_train.shape) == 2:
            X_train = X_train.reshape(-1, self.sequence_length, self.n_features)

        # Scale features
        original_shape = X_train.shape
        X_train_scaled = self.scaler_X.fit_transform(
            X_train.reshape(-1, self.n_features)
        ).reshape(original_shape)

        y_train_scaled = self.scaler_y.fit_transform(
            y_train.reshape(-1, 1)
        ).flatten()

        validation_data = None
        if X_val is not None and y_val is not None:
            if len(X_val.shape) == 2:
                X_val = X_val.reshape(-1, self.sequence_length, self.n_features)

            X_val_scaled = self.scaler_X.transform(
                X_val.reshape(-1, self.n_features)
            ).reshape(X_val.shape)
            y_val_scaled = self.scaler_y.transform(
                y_val.reshape(-1, 1)
            ).flatten()
            validation_data = (X_val_scaled, y_val_scaled)

        # Callbacks
        callbacks = [
            EarlyStopping(patience=20, restore_best_weights=True, monitor='val_loss' if validation_data else 'loss'),
            ReduceLROnPlateau(factor=0.5, patience=8, min_lr=0.00001, monitor='val_loss' if validation_data else 'loss')
        ]

        if model_path:
            checkpoint = ModelCheckpoint(
                model_path,
                save_best_only=True,
                monitor='val_loss' if validation_data else 'loss',
                mode='min'
            )
            callbacks.append(checkpoint)

        # Train
        history = self.model.fit(
            X_train_scaled, y_train_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )

        # Store history
        history_dict = {
            'timestamp': datetime.now().isoformat(),
            'epochs_completed': len(history.history['loss']),
            'final_loss': float(history.history['loss'][-1]),
            'final_mae': float(history.history['mae'][-1]) if 'mae' in history.history else None,
            'samples': len(X_train)
        }

        if validation_data:
            history_dict['final_val_loss'] = float(history.history['val_loss'][-1])
            history_dict['final_val_mae'] = float(history.history['val_mae'][-1]) if 'val_mae' in history.history else None

        self.training_history.append(history_dict)

        logger.info(f" Global model trained: {len(X_train)} sequences, loss: {history_dict['final_loss']:.4f}")
        return history

    def predict(self, X):
        """Predict readiness score"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")

        # Handle different input shapes
        if len(X.shape) == 2:
            if X.shape[0] == self.sequence_length and X.shape[1] == self.n_features:
                X = X.reshape(1, self.sequence_length, self.n_features)
            else:
                raise ValueError(f"Expected 3D input (batch, seq_len, features) or 2D (seq_len, features). Got {X.shape}")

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

        model_path = os.path.join(directory, 'global_model.h5')
        self.model.save(model_path)

        with open(os.path.join(directory, 'global_scaler_X.pkl'), 'wb') as f:
            pickle.dump(self.scaler_X, f)
        with open(os.path.join(directory, 'global_scaler_y.pkl'), 'wb') as f:
            pickle.dump(self.scaler_y, f)

        metadata = {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'training_history': self.training_history,
            'last_saved': datetime.now().isoformat(),
            'model_type': 'global'
        }
        with open(os.path.join(directory, 'global_metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f" Global model saved to {directory}")

    def load(self, directory):
        """Load model and scalers"""
        model_path = os.path.join(directory, 'global_model.h5')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model = load_model(model_path)
        self.built = True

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

        logger.info(f" Global model loaded from {directory}")
        return self

    def get_summary(self):
        """Get model summary"""
        if self.model is None:
            return {"error": "Model not built"}

        return {
            'type': 'global',
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'total_params': self.model.count_params(),
            'trainable_params': sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]),
            'built': self.built,
            'training_sessions': len(self.training_history),
            'last_trained': self.training_history[-1]['timestamp'] if self.training_history else None
        }
