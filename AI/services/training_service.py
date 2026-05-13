# services/training_service.py
import os
import logging
import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

from models.lstsm_models import PracticeLSTM, GlobalLSTM

logger = logging.getLogger(__name__)

class TrainingService:
    """Service for training LSTM models"""

    def __init__(self, student_id: str, config, model_dir: str, features_dir: str):
        self.student_id = student_id
        self.config = config
        self.model_dir = model_dir
        self.features_dir = features_dir

        self.practice_data = None
        self.global_data = None

        # Create directories
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(features_dir, exist_ok=True)

    def load_student_data(self) -> bool:
        """Load student's practice and test data"""
        try:
            # Load practice features
            practice_path = os.path.join(self.features_dir, 'practice_features.csv')
            if os.path.exists(practice_path):
                self.practice_data = pd.read_csv(practice_path)
                logger.info(f"Loaded {len(self.practice_data)} practice records")

            # Load global features
            global_path = os.path.join(self.features_dir, 'global_features.csv')
            if os.path.exists(global_path):
                self.global_data = pd.read_csv(global_path)
                logger.info(f"Loaded {len(self.global_data)} global records")

            return self.practice_data is not None or self.global_data is not None

        except Exception as e:
            logger.error(f"Error loading student data: {e}")
            return False

    def prepare_practice_data(self) -> Optional[Dict[str, Any]]:
        """Prepare practice data for training"""
        if self.practice_data is None or len(self.practice_data) < self.config.PRACTICE_SEQUENCE_LENGTH + 5:
            logger.warning(f"Insufficient practice data: {len(self.practice_data) if self.practice_data is not None else 0}")
            return None

        try:
            # Feature columns
            feature_cols = self.config.PRACTICE_FEATURES

            # Ensure all feature columns exist
            available_cols = [col for col in feature_cols if col in self.practice_data.columns]

            if len(available_cols) < 5:
                logger.warning(f"Only {len(available_cols)} practice features available")
                return None

            # Extract features and target
            X = self.practice_data[available_cols].values
            y = self.practice_data[self.config.PRACTICE_TARGET].values if self.config.PRACTICE_TARGET in self.practice_data.columns else None

            if y is None:
                logger.warning("Target column not found")
                return None

            # Create sequences
            model = PracticeLSTM(
                sequence_length=self.config.PRACTICE_SEQUENCE_LENGTH,
                n_features=len(available_cols)
            )

            X_seq, y_seq = model.prepare_sequences(X, y)

            if len(X_seq) < 10:
                logger.warning(f"Only {len(X_seq)} sequences created")
                return None

            # Split data
            split_idx = int(len(X_seq) * (1 - self.config.TEST_SPLIT))
            val_split = int(split_idx * (1 - self.config.VALIDATION_SPLIT))

            X_train = X_seq[:val_split]
            y_train = y_seq[:val_split]
            X_val = X_seq[val_split:split_idx]
            y_val = y_seq[val_split:split_idx]
            X_test = X_seq[split_idx:]
            y_test = y_seq[split_idx:]

            return {
                'X_train': X_train,
                'y_train': y_train,
                'X_val': X_val,
                'y_val': y_val,
                'X_test': X_test,
                'y_test': y_test,
                'feature_names': available_cols,
                'n_features': len(available_cols),
                'sequence_length': self.config.PRACTICE_SEQUENCE_LENGTH,
                'total_samples': len(X_seq)
            }

        except Exception as e:
            logger.error(f"Error preparing practice data: {e}")
            return None

    def prepare_global_data(self) -> Optional[Dict[str, Any]]:
        """Prepare global data for training"""
        if self.global_data is None or len(self.global_data) < self.config.GLOBAL_SEQUENCE_LENGTH + 3:
            logger.warning(f"Insufficient global data: {len(self.global_data) if self.global_data is not None else 0}")
            return None

        try:
            # Feature columns
            feature_cols = self.config.GLOBAL_FEATURES

            # Ensure all feature columns exist
            available_cols = [col for col in feature_cols if col in self.global_data.columns]

            if len(available_cols) < 5:
                logger.warning(f"Only {len(available_cols)} global features available")
                return None

            # Extract features and target
            X = self.global_data[available_cols].values
            y = self.global_data[self.config.GLOBAL_TARGET].values if self.config.GLOBAL_TARGET in self.global_data.columns else None

            if y is None:
                logger.warning("Global target column not found")
                return None

            # Create sequences
            model = GlobalLSTM(
                sequence_length=self.config.GLOBAL_SEQUENCE_LENGTH,
                n_features=len(available_cols)
            )

            X_seq, y_seq = model.prepare_sequences(X, y)

            if len(X_seq) < 5:
                logger.warning(f"Only {len(X_seq)} global sequences created")
                return None

            # Split data
            split_idx = int(len(X_seq) * (1 - self.config.TEST_SPLIT))
            val_split = int(split_idx * (1 - self.config.VALIDATION_SPLIT))

            X_train = X_seq[:val_split]
            y_train = y_seq[:val_split]
            X_val = X_seq[val_split:split_idx]
            y_val = y_seq[val_split:split_idx]
            X_test = X_seq[split_idx:]
            y_test = y_seq[split_idx:]

            return {
                'X_train': X_train,
                'y_train': y_train,
                'X_val': X_val,
                'y_val': y_val,
                'X_test': X_test,
                'y_test': y_test,
                'feature_names': available_cols,
                'n_features': len(available_cols),
                'sequence_length': self.config.GLOBAL_SEQUENCE_LENGTH,
                'total_samples': len(X_seq)
            }

        except Exception as e:
            logger.error(f"Error preparing global data: {e}")
            return None

    def train_practice_model(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Train practice model"""
        try:
            model = PracticeLSTM(
                sequence_length=data['sequence_length'],
                n_features=data['n_features']
            )

            # Build model
            model.build_model()

            # Train
            history = model.train(
                X_train=data['X_train'],
                y_train=data['y_train'],
                X_val=data.get('X_val'),
                y_val=data.get('y_val'),
                epochs=kwargs.get('epochs', self.config.EPOCHS),
                batch_size=kwargs.get('batch_size', self.config.BATCH_SIZE),
                model_path=os.path.join(self.model_dir, 'practice_model.h5'),
                verbose=0
            )

            # Save model
            model.save(self.model_dir)

            # Evaluate on test set
            test_loss, test_mae = None, None
            if data.get('X_test') is not None and len(data['X_test']) > 0:
                test_loss, test_mae = model.model.evaluate(
                    data['X_test'], data['y_test'], verbose=0
                )

            result = {
                'success': True,
                'model_type': 'practice',
                'training_samples': len(data['X_train']),
                'validation_samples': len(data.get('X_val', [])),
                'test_samples': len(data.get('X_test', [])),
                'final_loss': float(history.history['loss'][-1]),
                'final_mae': float(history.history['mae'][-1]) if 'mae' in history.history else None,
                'test_loss': float(test_loss) if test_loss else None,
                'test_mae': float(test_mae) if test_mae else None,
                'epochs_completed': len(history.history['loss']),
                'feature_names': data['feature_names'],
                'timestamp': datetime.now().isoformat()
            }

            if data.get('X_val') is not None:
                result['val_loss'] = float(history.history['val_loss'][-1])
                result['val_mae'] = float(history.history['val_mae'][-1]) if 'val_mae' in history.history else None

            logger.info(f"Practice model training complete: loss={result['final_loss']:.4f}")
            return result

        except Exception as e:
            logger.error(f"Error training practice model: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def train_global_model(self, data: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Train global model"""
        try:
            model = GlobalLSTM(
                sequence_length=data['sequence_length'],
                n_features=data['n_features']
            )

            # Build model
            model.build_model()

            # Train
            history = model.train(
                X_train=data['X_train'],
                y_train=data['y_train'],
                X_val=data.get('X_val'),
                y_val=data.get('y_val'),
                epochs=kwargs.get('epochs', self.config.EPOCHS),
                batch_size=kwargs.get('batch_size', 16),
                model_path=os.path.join(self.model_dir, 'global_model.h5'),
                verbose=0
            )

            # Save model
            model.save(self.model_dir)

            # Evaluate on test set
            test_loss, test_mae = None, None
            if data.get('X_test') is not None and len(data['X_test']) > 0:
                test_loss, test_mae = model.model.evaluate(
                    data['X_test'], data['y_test'], verbose=0
                )

            result = {
                'success': True,
                'model_type': 'global',
                'training_samples': len(data['X_train']),
                'validation_samples': len(data.get('X_val', [])),
                'test_samples': len(data.get('X_test', [])),
                'final_loss': float(history.history['loss'][-1]),
                'final_mae': float(history.history['mae'][-1]) if 'mae' in history.history else None,
                'test_loss': float(test_loss) if test_loss else None,
                'test_mae': float(test_mae) if test_mae else None,
                'epochs_completed': len(history.history['loss']),
                'feature_names': data['feature_names'],
                'timestamp': datetime.now().isoformat()
            }

            if data.get('X_val') is not None:
                result['val_loss'] = float(history.history['val_loss'][-1])
                result['val_mae'] = float(history.history['val_mae'][-1]) if 'val_mae' in history.history else None

            logger.info(f"Global model training complete: loss={result['final_loss']:.4f}")
            return result

        except Exception as e:
            logger.error(f"Error training global model: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def train_all_models(self) -> Dict[str, Any]:
        """Train both practice and global models"""
        results = {}

        # Train practice model
        practice_data = self.prepare_practice_data()
        if practice_data:
            results['practice'] = self.train_practice_model(practice_data)
        else:
            results['practice'] = {'success': False, 'error': 'Insufficient practice data'}

        # Train global model
        global_data = self.prepare_global_data()
        if global_data:
            results['global'] = self.train_global_model(global_data)
        else:
            results['global'] = {'success': False, 'error': 'Insufficient global data'}

        return results
