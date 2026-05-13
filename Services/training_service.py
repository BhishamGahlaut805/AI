# services/training_service.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging
from datetime import datetime
import json

from config import Config
from models.LSTM_Prediction_model import PracticeLSTM, GlobalLSTM
from Services.feature_engineering import FeatureEngineeringService

logger = logging.getLogger(__name__)

class TrainingService:
    """Service for training LSTM models on student data"""

    def __init__(self, student_id):
        self.student_id = student_id
        self.student_dir = os.path.join(Config.STUDENTS_DIR, student_id)
        self.feature_service = FeatureEngineeringService(student_id)
        self.practice_model = None
        self.global_model = None

    def load_student_data(self):
        """Load all CSV data for the student"""
        # Define file paths
        behavior_path = os.path.join(self.student_dir, 'raw_data', 'behavior_logs.csv')
        responses_path = os.path.join(self.student_dir, 'raw_data', 'question_responses.csv')
        sessions_path = os.path.join(self.student_dir, 'raw_data', 'sessions.csv')

        # Check if files exist
        if not all(os.path.exists(p) for p in [responses_path, sessions_path]):
            logger.warning(f"Missing data files for student {self.student_id}")
            return False

        # Load data into feature service
        return self.feature_service.load_csv_data(
            behavior_path, responses_path, sessions_path
        )

    def prepare_practice_data(self):
        """Prepare practice mode training data"""
        # Calculate features
        practice_features = self.feature_service.calculate_practice_features()

        if practice_features.empty:
            logger.warning("No practice features available")
            return None, None

        # Save features to CSV
        features_dir = os.path.join(self.student_dir, 'features')
        os.makedirs(features_dir, exist_ok=True)
        features_path = os.path.join(features_dir, 'practice_features.csv')
        practice_features.to_csv(features_path, index=False)

        # Prepare sequences
        feature_cols = Config.PRACTICE_FEATURES
        target_col = Config.PRACTICE_TARGET

        X = practice_features[feature_cols].values
        y = practice_features[target_col].values

        # Create sequences
        X_seq, y_seq = [], []
        seq_length = Config.PRACTICE_SEQUENCE_LENGTH

        for i in range(len(X) - seq_length):
            X_seq.append(X[i:i + seq_length])
            y_seq.append(y[i + seq_length])

        if len(X_seq) < 10:
            logger.warning(f"Not enough sequences: {len(X_seq)}")
            return None, None

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)

        # Split data
        split_idx = int(len(X_seq) * (1 - Config.TEST_SPLIT))
        X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
        y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

        # Further split train into train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=Config.VALIDATION_SPLIT,
            shuffle=False
        )

        logger.info(f"Practice data prepared: Train {len(X_train)}, Val {len(X_val)}, Test {len(X_test)}")

        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }

    def prepare_global_data(self):
        """Prepare global mode training data"""
        # Calculate features
        global_features = self.feature_service.calculate_global_features()

        if global_features.empty:
            logger.warning("No global features available")
            return None, None

        # Save features to CSV
        features_dir = os.path.join(self.student_dir, 'features')
        os.makedirs(features_dir, exist_ok=True)
        features_path = os.path.join(features_dir, 'global_features.csv')
        global_features.to_csv(features_path, index=False)

        # Prepare sequences
        feature_cols = Config.GLOBAL_FEATURES
        target_col = Config.GLOBAL_TARGET

        X = global_features[feature_cols].values
        y = global_features[target_col].values

        # Create sequences
        X_seq, y_seq = [], []
        seq_length = Config.GLOBAL_SEQUENCE_LENGTH

        for i in range(len(X) - seq_length):
            X_seq.append(X[i:i + seq_length])
            y_seq.append(y[i + seq_length])

        if len(X_seq) < 5:
            logger.warning(f"Not enough global sequences: {len(X_seq)}")
            return None, None

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)

        # Split data
        split_idx = int(len(X_seq) * (1 - Config.TEST_SPLIT))
        X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
        y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

        # Further split train into train/val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=Config.VALIDATION_SPLIT,
            shuffle=False
        )

        logger.info(f"Global data prepared: Train {len(X_train)}, Val {len(X_val)}, Test {len(X_test)}")

        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }

    def train_practice_model(self, data_dict):
        """Train practice LSTM model"""
        if data_dict is None:
            return None

        # Initialize model
        self.practice_model = PracticeLSTM(
            sequence_length=Config.PRACTICE_SEQUENCE_LENGTH,
            n_features=len(Config.PRACTICE_FEATURES)
        )

        # Model path
        models_dir = os.path.join(self.student_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, 'practice_model_checkpoint.h5')

        # Train
        history = self.practice_model.train(
            data_dict['X_train'], data_dict['y_train'],
            data_dict['X_val'], data_dict['y_val'],
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            model_path=model_path
        )

        # Evaluate on test set
        if len(data_dict['X_test']) > 0:
            test_pred = self.practice_model.predict(data_dict['X_test'])
            test_mse = np.mean((test_pred - data_dict['y_test']) ** 2)
            test_mae = np.mean(np.abs(test_pred - data_dict['y_test']))
            logger.info(f"Practice model test - MSE: {test_mse:.4f}, MAE: {test_mae:.4f}")

        # Save final model
        self.practice_model.save(models_dir)

        return {
            'history': history.history,
            'test_metrics': {
                'mse': test_mse if 'test_mse' in locals() else None,
                'mae': test_mae if 'test_mae' in locals() else None
            }
        }

    def train_global_model(self, data_dict):
        """Train global LSTM model"""
        if data_dict is None:
            return None

        # Initialize model
        self.global_model = GlobalLSTM(
            sequence_length=Config.GLOBAL_SEQUENCE_LENGTH,
            n_features=len(Config.GLOBAL_FEATURES)
        )

        # Model path
        models_dir = os.path.join(self.student_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, 'global_model_checkpoint.h5')

        # Train
        history = self.global_model.train(
            data_dict['X_train'], data_dict['y_train'],
            data_dict['X_val'], data_dict['y_val'],
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE // 2,
            model_path=model_path
        )

        # Evaluate on test set
        if len(data_dict['X_test']) > 0:
            test_pred = self.global_model.predict(data_dict['X_test'])
            test_mse = np.mean((test_pred - data_dict['y_test']) ** 2)
            test_mae = np.mean(np.abs(test_pred - data_dict['y_test']))
            logger.info(f"Global model test - MSE: {test_mse:.4f}, MAE: {test_mae:.4f}")

        # Save final model
        self.global_model.save(models_dir)

        return {
            'history': history.history,
            'test_metrics': {
                'mse': test_mse if 'test_mse' in locals() else None,
                'mae': test_mae if 'test_mae' in locals() else None
            }
        }

    def train_all_models(self):
        """Train both practice and global models"""
        results = {
            'student_id': self.student_id,
            'timestamp': datetime.now().isoformat(),
            'practice': None,
            'global': None
        }

        # Load data
        if not self.load_student_data():
            results['error'] = 'Failed to load student data'
            return results

        # Train practice model
        practice_data = self.prepare_practice_data()
        if practice_data:
            results['practice'] = self.train_practice_model(practice_data)

        # Train global model
        global_data = self.prepare_global_data()
        if global_data:
            results['global'] = self.train_global_model(global_data)

        # Save training results
        results_path = os.path.join(self.student_dir, 'models', 'training_results.json')
        with open(results_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            results_json = json.loads(json.dumps(results, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
            json.dump(results_json, f, indent=2)

        logger.info(f"Training completed for student {self.student_id}")
        return results
