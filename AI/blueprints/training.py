# blueprints/training.py
from flask import Blueprint, request, jsonify, current_app
import os
import logging
import threading
import json
from datetime import datetime
import pandas as pd
import numpy as np

from services.training_service import TrainingService
from models.lstsm_models import PracticeLSTM, GlobalLSTM

training_bp = Blueprint('training', __name__)
logger = logging.getLogger(__name__)

# Store training jobs
training_jobs = {}

@training_bp.route('/performance/<student_id>', methods=['GET'])
def get_performance_metrics(student_id):
    """Get comprehensive performance metrics for dashboard"""
    try:
        student_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id)
        features_dir = os.path.join(student_dir, 'features')
        models_dir = os.path.join(student_dir, 'models')

        performance_data = {
            'practice': {},
            'global': {},
            'comparisons': {},
            'trends': {},
            'weak_areas': [],
            'strong_areas': []
        }

        # Load practice features
        practice_features_path = os.path.join(features_dir, 'practice_features.csv')
        if os.path.exists(practice_features_path):
            df_practice = pd.read_csv(practice_features_path)

            # Calculate practice metrics
            performance_data['practice'] = {
                'accuracy_over_time': df_practice['accuracy'].tolist()[-50:] if 'accuracy' in df_practice.columns else [],
                'difficulty_progression': df_practice['current_question_difficulty'].tolist()[-50:] if 'current_question_difficulty' in df_practice.columns else [],
                'response_time_trend': df_practice['normalized_response_time'].tolist()[-50:] if 'normalized_response_time' in df_practice.columns else [],
                'stress_pattern': df_practice['stress_score'].tolist()[-50:] if 'stress_score' in df_practice.columns else [],
                'fatigue_pattern': df_practice['fatigue_indicator'].tolist()[-50:] if 'fatigue_indicator' in df_practice.columns else [],
                'concept_mastery_trend': df_practice['concept_mastery_score'].tolist()[-50:] if 'concept_mastery_score' in df_practice.columns else [],
                'summary_stats': {
                    'avg_accuracy': float(df_practice['accuracy'].mean()) if 'accuracy' in df_practice.columns else 0,
                    'avg_difficulty': float(df_practice['current_question_difficulty'].mean()) if 'current_question_difficulty' in df_practice.columns else 0.5,
                    'avg_response_time': float(df_practice['normalized_response_time'].mean()) if 'normalized_response_time' in df_practice.columns else 0,
                    'avg_stress': float(df_practice['stress_score'].mean()) if 'stress_score' in df_practice.columns else 0,
                    'total_questions': len(df_practice)
                }
            }

        # Load global features
        global_features_path = os.path.join(features_dir, 'global_features.csv')
        if os.path.exists(global_features_path):
            df_global = pd.read_csv(global_features_path)

            performance_data['global'] = {
                'session_accuracy': df_global['session_accuracy_avg'].tolist() if 'session_accuracy_avg' in df_global.columns else [],
                'readiness_scores': df_global['readiness_difficulty_score'].tolist() if 'readiness_difficulty_score' in df_global.columns else [],
                'max_difficulty_sustained': df_global['max_difficulty_sustained'].tolist() if 'max_difficulty_sustained' in df_global.columns else [],
                'burnout_risk': df_global['burnout_risk_index'].tolist() if 'burnout_risk_index' in df_global.columns else [],
                'consistency': df_global['consistency_index'].tolist() if 'consistency_index' in df_global.columns else [],
                'summary_stats': {
                    'avg_session_accuracy': float(df_global['session_accuracy_avg'].mean()) if 'session_accuracy_avg' in df_global.columns else 0,
                    'avg_readiness': float(df_global['readiness_difficulty_score'].mean()) if 'readiness_difficulty_score' in df_global.columns else 0.5,
                    'avg_burnout_risk': float(df_global['burnout_risk_index'].mean()) if 'burnout_risk_index' in df_global.columns else 0,
                    'avg_consistency': float(df_global['consistency_index'].mean()) if 'consistency_index' in df_global.columns else 0,
                    'total_sessions': len(df_global)
                }
            }

        # Identify weak and strong areas from practice data
        if os.path.exists(practice_features_path) and 'concept_mastery_score' in df_practice.columns:
            df_practice = pd.read_csv(practice_features_path)
            if 'concept_area' in df_practice.columns:
                concept_mastery = df_practice.groupby('concept_area')['concept_mastery_score'].mean().to_dict()

                for concept, mastery in concept_mastery.items():
                    if mastery < 0.4:
                        performance_data['weak_areas'].append({
                            'concept': concept,
                            'mastery_score': float(mastery),
                            'recommendation': f'Practice more on {concept}'
                        })
                    elif mastery > 0.8:
                        performance_data['strong_areas'].append({
                            'concept': concept,
                            'mastery_score': float(mastery),
                            'recommendation': f'Ready for advanced topics in {concept}'
                        })

        # Generate trend analysis
        if os.path.exists(practice_features_path) and len(df_practice) >= 10:
            df_practice = pd.read_csv(practice_features_path)
            if len(df_practice) >= 20:
                recent = df_practice.tail(10)
                earlier = df_practice.tail(20).head(10)

                performance_data['trends'] = {
                    'accuracy_trend': 'improving' if recent['accuracy'].mean() > earlier['accuracy'].mean() else 'declining' if recent['accuracy'].mean() < earlier['accuracy'].mean() else 'stable',
                    'difficulty_trend': 'increasing' if recent['current_question_difficulty'].mean() > earlier['current_question_difficulty'].mean() else 'decreasing' if recent['current_question_difficulty'].mean() < earlier['current_question_difficulty'].mean() else 'stable',
                    'stress_trend': 'increasing' if recent['stress_score'].mean() > earlier['stress_score'].mean() else 'decreasing' if recent['stress_score'].mean() < earlier['stress_score'].mean() else 'stable',
                    'improvement_rate': float((recent['accuracy'].mean() - earlier['accuracy'].mean()) * 100)
                }

        return jsonify({
            'success': True,
            'performance_data': performance_data,
            'updated_at': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error getting performance metrics: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/start/<student_id>', methods=['POST'])
def start_training(student_id):
    """Start model training for a student"""
    try:
        # Check if student exists
        student_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id)
        if not os.path.exists(student_dir):
            return jsonify({
                'success': False,
                'error': 'Student not found'
            }), 404

        # Check if already training
        if student_id in training_jobs and training_jobs[student_id]['status'] == 'training':
            return jsonify({
                'success': False,
                'error': 'Training already in progress',
                'job_info': training_jobs[student_id]
            }), 400

        # Get request data
        data = request.get_json() or {}
        model_type = data.get('model_type', 'both')
        force_retrain = data.get('force_retrain', False)
        hyperparameters = data.get('hyperparameters', {})

        # Validate model type
        if model_type not in ['practice', 'global', 'both']:
            return jsonify({
                'success': False,
                'error': "model_type must be 'practice', 'global', or 'both'"
            }), 400

        # Create job ID
        job_id = f"{student_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{model_type}"

        # Initialize job
        training_jobs[student_id] = {
            'job_id': job_id,
            'student_id': student_id,
            'status': 'training',
            'started_at': datetime.now().isoformat(),
            'model_type': model_type,
            'force_retrain': force_retrain,
            'hyperparameters': hyperparameters,
            'progress': 0,
            'stage': 'initializing',
            'results': {},
            'errors': []
        }

        def train_background():
            """Background training thread"""
            try:
                # Initialize training service
                service = TrainingService(
                    student_id=student_id,
                    config=current_app.config,
                    model_dir=os.path.join(student_dir, 'models'),
                    features_dir=os.path.join(student_dir, 'features')
                )

                # Update job status
                training_jobs[student_id]['stage'] = 'loading_data'

                # Load student data
                if not service.load_student_data():
                    training_jobs[student_id]['status'] = 'failed'
                    training_jobs[student_id]['errors'].append('No training data found')
                    return

                results = {}

                # Train based on model type
                if model_type in ['practice', 'both']:
                    training_jobs[student_id]['stage'] = 'preparing_practice_data'
                    training_jobs[student_id]['progress'] = 20

                    practice_data = service.prepare_practice_data()

                    if practice_data or force_retrain:
                        training_jobs[student_id]['stage'] = 'training_practice_model'
                        training_jobs[student_id]['progress'] = 30

                        practice_result = service.train_practice_model(
                            data=practice_data,
                            **hyperparameters
                        )
                        results['practice'] = practice_result
                    else:
                        training_jobs[student_id]['warnings'] = training_jobs[student_id].get('warnings', [])
                        training_jobs[student_id]['warnings'].append('Insufficient practice data')

                if model_type in ['global', 'both']:
                    training_jobs[student_id]['stage'] = 'preparing_global_data'
                    training_jobs[student_id]['progress'] = 50

                    global_data = service.prepare_global_data()

                    if global_data or force_retrain:
                        training_jobs[student_id]['stage'] = 'training_global_model'
                        training_jobs[student_id]['progress'] = 60

                        global_result = service.train_global_model(
                            data=global_data,
                            **hyperparameters
                        )
                        results['global'] = global_result
                    else:
                        training_jobs[student_id]['warnings'] = training_jobs[student_id].get('warnings', [])
                        training_jobs[student_id]['warnings'].append('Insufficient global data')

                # Save results
                training_jobs[student_id]['results'] = results
                training_jobs[student_id]['status'] = 'completed'
                training_jobs[student_id]['stage'] = 'completed'
                training_jobs[student_id]['progress'] = 100
                training_jobs[student_id]['completed_at'] = datetime.now().isoformat()

                # Save training metadata
                metadata_path = os.path.join(student_dir, 'models', 'training_history.json')
                history = []
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        history = json.load(f)

                history.append({
                    'job_id': job_id,
                    'timestamp': training_jobs[student_id]['completed_at'],
                    'model_type': model_type,
                    'results': results,
                    'warnings': training_jobs[student_id].get('warnings', [])
                })

                with open(metadata_path, 'w') as f:
                    json.dump(history[-10:], f, indent=2)  # Keep last 10 entries

            except Exception as e:
                logger.error(f"Training error for student {student_id}: {e}", exc_info=True)
                training_jobs[student_id]['status'] = 'failed'
                training_jobs[student_id]['stage'] = 'error'
                training_jobs[student_id]['errors'].append(str(e))
                training_jobs[student_id]['completed_at'] = datetime.now().isoformat()

        # Start background thread
        thread = threading.Thread(target=train_background)
        thread.daemon = True
        thread.start()

        return jsonify({
            'success': True,
            'message': f'Training started for {model_type} model(s)',
            'job_id': job_id,
            'student_id': student_id,
            'model_type': model_type,
            'status_url': f'/api/training/status/{student_id}'
        }), 200

    except Exception as e:
        logger.error(f"Error starting training: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/status/<student_id>', methods=['GET'])
def get_training_status(student_id):
    """Get current training status for a student"""
    try:
        if student_id in training_jobs:
            return jsonify({
                'success': True,
                'training': training_jobs[student_id]
            })

        # Check if there's a completed training in history
        student_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id)
        history_path = os.path.join(student_dir, 'models', 'training_history.json')

        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)

            if history:
                return jsonify({
                    'success': True,
                    'training': {
                        'status': 'completed',
                        'history': history[-1],
                        'all_history': history
                    }
                })

        return jsonify({
            'success': False,
            'error': 'No training job found'
        }), 404

    except Exception as e:
        logger.error(f"Error getting training status: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/cancel/<student_id>', methods=['POST'])
def cancel_training(student_id):
    """Cancel ongoing training"""
    try:
        if student_id in training_jobs and training_jobs[student_id]['status'] == 'training':
            training_jobs[student_id]['status'] = 'cancelled'
            training_jobs[student_id]['stage'] = 'cancelled'
            training_jobs[student_id]['completed_at'] = datetime.now().isoformat()

            return jsonify({
                'success': True,
                'message': 'Training cancelled'
            })

        return jsonify({
            'success': False,
            'error': 'No active training found'
        }), 404

    except Exception as e:
        logger.error(f"Error cancelling training: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/history/<student_id>', methods=['GET'])
def get_training_history(student_id):
    """Get training history for a student"""
    try:
        student_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id)
        history_path = os.path.join(student_dir, 'models', 'training_history.json')

        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)

            return jsonify({
                'success': True,
                'history': history,
                'total_entries': len(history)
            })

        return jsonify({
            'success': True,
            'history': [],
            'total_entries': 0
        })

    except Exception as e:
        logger.error(f"Error getting training history: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/models/<student_id>', methods=['GET'])
def list_models(student_id):
    """List all trained models for a student"""
    try:
        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        if not os.path.exists(models_dir):
            return jsonify({
                'success': True,
                'models': []
            })

        models = []

        # Check for practice model
        practice_path = os.path.join(models_dir, 'practice_model.h5')
        if os.path.exists(practice_path):
            stats = os.stat(practice_path)
            model_info = {
                'type': 'practice',
                'name': 'practice_model.h5',
                'size': stats.st_size,
                'created': datetime.fromtimestamp(stats.st_ctime).isoformat(),
                'modified': datetime.fromtimestamp(stats.st_mtime).isoformat()
            }

            # Load metadata
            meta_path = os.path.join(models_dir, 'practice_metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    model_info['metadata'] = json.load(f)

            models.append(model_info)

        # Check for global model
        global_path = os.path.join(models_dir, 'global_model.h5')
        if os.path.exists(global_path):
            stats = os.stat(global_path)
            model_info = {
                'type': 'global',
                'name': 'global_model.h5',
                'size': stats.st_size,
                'created': datetime.fromtimestamp(stats.st_ctime).isoformat(),
                'modified': datetime.fromtimestamp(stats.st_mtime).isoformat()
            }

            meta_path = os.path.join(models_dir, 'global_metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    model_info['metadata'] = json.load(f)

            models.append(model_info)

        return jsonify({
            'success': True,
            'models': models,
            'total': len(models)
        })

    except Exception as e:
        logger.error(f"Error listing models: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/delete/<student_id>/<model_type>', methods=['DELETE'])
def delete_model(student_id, model_type):
    """Delete a specific model"""
    try:
        if model_type not in ['practice', 'global']:
            return jsonify({
                'success': False,
                'error': "model_type must be 'practice' or 'global'"
            }), 400

        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        files_to_delete = [
            f'{model_type}_model.h5',
            f'{model_type}_scaler_X.pkl',
            f'{model_type}_scaler_y.pkl',
            f'{model_type}_metadata.json'
        ]

        deleted = []
        not_found = []

        for filename in files_to_delete:
            file_path = os.path.join(models_dir, filename)
            if os.path.exists(file_path):
                os.remove(file_path)
                deleted.append(filename)
            else:
                not_found.append(filename)

        return jsonify({
            'success': True,
            'message': f'Deleted {len(deleted)} files for {model_type} model',
            'deleted': deleted,
            'not_found': not_found
        })

    except Exception as e:
        logger.error(f"Error deleting model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/features/<student_id>', methods=['GET'])
def get_features(student_id):
    """Get calculated features for a student"""
    try:
        feature_type = request.args.get('type', 'practice')

        if feature_type not in ['practice', 'global']:
            return jsonify({
                'success': False,
                'error': "type must be 'practice' or 'global'"
            }), 400

        features_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'features')
        features_path = os.path.join(features_dir, f'{feature_type}_features.csv')

        if not os.path.exists(features_path):
            return jsonify({
                'success': False,
                'error': f'No {feature_type} features found'
            }), 404

        # Read and analyze features
        df = pd.read_csv(features_path)

        summary = {
            'total_rows': len(df),
            'columns': list(df.columns),
            'date_range': {
                'start': df['timestamp'].min() if 'timestamp' in df.columns else None,
                'end': df['timestamp'].max() if 'timestamp' in df.columns else None
            },
            'statistics': {}
        }

        # Calculate statistics for numeric columns
        for col in df.select_dtypes(include=[np.number]).columns:
            if col != 'timestamp':
                summary['statistics'][col] = {
                    'mean': float(df[col].mean()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'q1': float(df[col].quantile(0.25)),
                    'median': float(df[col].median()),
                    'q3': float(df[col].quantile(0.75))
                }

        return jsonify({
            'success': True,
            'feature_type': feature_type,
            'summary': summary,
            'preview': df.head(10).to_dict('records')
        })

    except Exception as e:
        logger.error(f"Error getting features: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/predict/<student_id>', methods=['POST'])
def predict_with_model(student_id):
    """
    Make prediction using trained model

    Expected JSON:
    {
        "model_type": "practice",  # "practice" or "global"
        "features": [...]  # Feature array or sequence
    }
    """
    try:
        data = request.get_json()

        if not data or 'model_type' not in data or 'features' not in data:
            return jsonify({
                'success': False,
                'error': 'Missing model_type or features'
            }), 400

        model_type = data['model_type']
        features = np.array(data['features'])

        if model_type not in ['practice', 'global']:
            return jsonify({
                'success': False,
                'error': "model_type must be 'practice' or 'global'"
            }), 400

        # Load appropriate model
        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        if model_type == 'practice':
            model = PracticeLSTM()
            model_path = os.path.join(models_dir, 'practice_model.h5')
        else:
            model = GlobalLSTM()
            model_path = os.path.join(models_dir, 'global_model.h5')

        if not os.path.exists(model_path):
            return jsonify({
                'success': False,
                'error': f'{model_type} model not found'
            }), 404

        # Load model
        model.load(models_dir)

        # Make prediction
        prediction = model.predict(features)

        return jsonify({
            'success': True,
            'model_type': model_type,
            'prediction': float(prediction[0]),
            'scaled_prediction': float(prediction[0] * 10) if model_type == 'practice' else float(prediction[0])
        })

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/performance/<student_id>/charts', methods=['GET'])
def get_chart_data(student_id):
    """Get formatted data for charts and graphs"""
    try:
        chart_data = {
            'accuracy_chart': {},
            'difficulty_chart': {},
            'concept_radar': {},
            'stress_fatigue_chart': {},
            'readiness_gauge': {},
            'session_performance': {}
        }

        student_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id)
        features_dir = os.path.join(student_dir, 'features')

        # Accuracy over time chart
        practice_path = os.path.join(features_dir, 'practice_features.csv')
        if os.path.exists(practice_path):
            df = pd.read_csv(practice_path)

            # Accuracy chart
            if 'accuracy' in df.columns:
                chart_data['accuracy_chart'] = {
                    'labels': list(range(min(30, len(df)))),
                    'datasets': [
                        {
                            'label': 'Accuracy',
                            'data': df['accuracy'].tail(30).tolist() if len(df) >= 30 else df['accuracy'].tolist(),
                            'borderColor': 'rgb(75, 192, 192)',
                            'tension': 0.1
                        },
                        {
                            'label': 'Moving Average (5)',
                            'data': df['accuracy'].rolling(5).mean().tail(30).tolist() if len(df) >= 5 else [],
                            'borderColor': 'rgb(255, 99, 132)',
                            'borderDash': [5, 5]
                        }
                    ]
                }

            # Difficulty progression chart
            if 'current_question_difficulty' in df.columns:
                chart_data['difficulty_chart'] = {
                    'labels': list(range(min(30, len(df)))),
                    'datasets': [
                        {
                            'label': 'Question Difficulty',
                            'data': df['current_question_difficulty'].tail(30).tolist() if len(df) >= 30 else df['current_question_difficulty'].tolist(),
                            'borderColor': 'rgb(153, 102, 255)',
                            'tension': 0.1
                        }
                    ]
                }

            # Stress and fatigue chart
            if 'stress_score' in df.columns and 'fatigue_indicator' in df.columns:
                chart_data['stress_fatigue_chart'] = {
                    'labels': list(range(min(30, len(df)))),
                    'datasets': [
                        {
                            'label': 'Stress Level',
                            'data': df['stress_score'].tail(30).tolist() if len(df) >= 30 else df['stress_score'].tolist(),
                            'borderColor': 'rgb(255, 99, 132)',
                            'fill': False
                        },
                        {
                            'label': 'Fatigue Index',
                            'data': df['fatigue_indicator'].tail(30).tolist() if len(df) >= 30 else df['fatigue_indicator'].tolist(),
                            'borderColor': 'rgb(54, 162, 235)',
                            'fill': False
                        }
                    ]
                }

            # Concept radar chart
            if 'concept_area' in df.columns and 'concept_mastery_score' in df.columns:
                concept_mastery = df.groupby('concept_area')['concept_mastery_score'].mean().tail(8)

                chart_data['concept_radar'] = {
                    'labels': list(concept_mastery.index),
                    'datasets': [{
                        'label': 'Concept Mastery',
                        'data': concept_mastery.tolist(),
                        'backgroundColor': 'rgba(54, 162, 235, 0.2)',
                        'borderColor': 'rgb(54, 162, 235)',
                        'pointBackgroundColor': 'rgb(54, 162, 235)'
                    }]
                }

        # Global readiness gauge
        global_path = os.path.join(features_dir, 'global_features.csv')
        if os.path.exists(global_path):
            df_global = pd.read_csv(global_path)

            if not df_global.empty and 'readiness_difficulty_score' in df_global.columns:
                latest_readiness = df_global['readiness_difficulty_score'].iloc[-1]

                chart_data['readiness_gauge'] = {
                    'value': float(latest_readiness * 100),
                    'min': 0,
                    'max': 100,
                    'thresholds': {
                        'low': 40,
                        'medium': 70,
                        'high': 90
                    }
                }

        return jsonify({
            'success': True,
            'chart_data': chart_data
        })

    except Exception as e:
        logger.error(f"Error getting chart data: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
        