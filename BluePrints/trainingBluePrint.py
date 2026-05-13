# blueprints/training_blueprint.py
from flask import Blueprint, request, jsonify, current_app
import os
from datetime import datetime
import threading
import logging
import pandas as pd
import numpy as np

from Services.training_service import TrainingService
from config import Config

training_bp = Blueprint('training', __name__)
logger = logging.getLogger(__name__)

# Store training jobs
training_jobs = {}

@training_bp.route('/start/<student_id>', methods=['POST'])
def start_training(student_id):
    """Start model training for a student"""
    try:
        # Check if student exists
        student_dir = os.path.join(Config.STUDENTS_DIR, student_id)
        if not os.path.exists(student_dir):
            return jsonify({
                'success': False,
                'error': 'Student not found'
            }), 404

        # Check if already training
        if student_id in training_jobs and training_jobs[student_id]['status'] == 'training':
            return jsonify({
                'success': False,
                'error': 'Training already in progress'
            }), 400

        # Get request data
        data = request.get_json() or {}
        model_type = data.get('model_type', 'both')  # 'practice', 'global', or 'both'

        # Start training in background thread
        job_id = f"{student_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        training_jobs[student_id] = {
            'job_id': job_id,
            'status': 'training',
            'started_at': datetime.now().isoformat(),
            'model_type': model_type,
            'progress': 0,
            'results': None
        }

        def train_background():
            try:
                service = TrainingService(student_id)

                if model_type == 'practice':
                    # Load data
                    if service.load_student_data():
                        practice_data = service.prepare_practice_data()
                        if practice_data:
                            training_jobs[student_id]['progress'] = 50
                            results = service.train_practice_model(practice_data)
                            training_jobs[student_id]['results'] = {'practice': results}
                    training_jobs[student_id]['progress'] = 100

                elif model_type == 'global':
                    if service.load_student_data():
                        global_data = service.prepare_global_data()
                        if global_data:
                            training_jobs[student_id]['progress'] = 50
                            results = service.train_global_model(global_data)
                            training_jobs[student_id]['results'] = {'global': results}
                    training_jobs[student_id]['progress'] = 100

                else:  # both
                    results = service.train_all_models()
                    training_jobs[student_id]['results'] = results
                    training_jobs[student_id]['progress'] = 100

                training_jobs[student_id]['status'] = 'completed'
                training_jobs[student_id]['completed_at'] = datetime.now().isoformat()

            except Exception as e:
                logger.error(f"Training error: {str(e)}")
                training_jobs[student_id]['status'] = 'failed'
                training_jobs[student_id]['error'] = str(e)

        thread = threading.Thread(target=train_background)
        thread.daemon = True
        thread.start()

        return jsonify({
            'success': True,
            'message': 'Training started',
            'job_id': job_id,
            'student_id': student_id,
            'model_type': model_type
        })

    except Exception as e:
        logger.error(f"Error starting training: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/status/<student_id>', methods=['GET'])
def get_training_status(student_id):
    """Get training status for a student"""
    if student_id in training_jobs:
        return jsonify({
            'success': True,
            'status': training_jobs[student_id]
        })
    else:
        return jsonify({
            'success': False,
            'error': 'No training job found'
        }), 404

@training_bp.route('/features/<student_id>', methods=['GET'])
def get_features(student_id):
    """Get calculated features for a student"""
    try:
        feature_type = request.args.get('type', 'practice')  # 'practice' or 'global'

        student_dir = os.path.join(Config.STUDENTS_DIR, student_id)
        features_dir = os.path.join(student_dir, 'features')

        if feature_type == 'practice':
            features_path = os.path.join(features_dir, 'practice_features.csv')
        else:
            features_path = os.path.join(features_dir, 'global_features.csv')

        if not os.path.exists(features_path):
            return jsonify({
                'success': False,
                'error': 'Features not found'
            }), 404

        # Return features summary
        import pandas as pd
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

        # Basic statistics for each feature
        for col in df.select_dtypes(include=[np.number]).columns:
            summary['statistics'][col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max())
            }

        return jsonify({
            'success': True,
            'feature_type': feature_type,
            'summary': summary
        })

    except Exception as e:
        logger.error(f"Error getting features: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@training_bp.route('/list/<student_id>', methods=['GET'])
def list_trained_models(student_id):
    """List all trained models for a student"""
    try:
        models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')

        if not os.path.exists(models_dir):
            return jsonify({
                'success': True,
                'models': []
            })

        models = []
        for filename in os.listdir(models_dir):
            if filename.endswith('.h5'):
                model_path = os.path.join(models_dir, filename)
                stats = os.stat(model_path)

                model_info = {
                    'name': filename,
                    'size': stats.st_size,
                    'created': datetime.fromtimestamp(stats.st_ctime).isoformat(),
                    'modified': datetime.fromtimestamp(stats.st_mtime).isoformat()
                }

                # Check for corresponding metadata
                meta_name = filename.replace('.h5', '_metadata.json')
                meta_path = os.path.join(models_dir, meta_name)
                if os.path.exists(meta_path):
                    import json
                    with open(meta_path, 'r') as f:
                        model_info['metadata'] = json.load(f)

                models.append(model_info)

        # Check for training results
        results_path = os.path.join(models_dir, 'training_results.json')
        results = None
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results = json.load(f)

        return jsonify({
            'success': True,
            'models': models,
            'training_results': results
        })

    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        return jsonify({
            'success': False,
                'error': str(e)
            }), 500

@training_bp.route('/performance/<student_id>', methods=['GET'])
def get_performance_metrics(student_id):
    """Get comprehensive performance metrics for dashboard"""
    try:
        from datetime import timedelta

        student_dir = os.path.join(Config.STUDENTS_DIR, student_id)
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
                'accuracy_over_time': df_practice['accuracy'].tolist()[-50:],
                'difficulty_progression': df_practice['current_question_difficulty'].tolist()[-50:],
                'response_time_trend': df_practice['normalized_response_time'].tolist()[-50:],
                'stress_pattern': df_practice['stress_score'].tolist()[-50:],
                'fatigue_pattern': df_practice['fatigue_indicator'].tolist()[-50:],
                'concept_mastery_trend': df_practice['concept_mastery_score'].tolist()[-50:],
                'summary_stats': {
                    'avg_accuracy': float(df_practice['accuracy'].mean()),
                    'avg_difficulty': float(df_practice['current_question_difficulty'].mean()),
                    'avg_response_time': float(df_practice['normalized_response_time'].mean()),
                    'avg_stress': float(df_practice['stress_score'].mean()),
                    'total_questions': len(df_practice)
                }
            }

        # Load global features
        global_features_path = os.path.join(features_dir, 'global_features.csv')
        if os.path.exists(global_features_path):
            df_global = pd.read_csv(global_features_path)

            performance_data['global'] = {
                'session_accuracy': df_global['session_accuracy_avg'].tolist(),
                'readiness_scores': df_global['readiness_difficulty_score'].tolist() if 'readiness_difficulty_score' in df_global.columns else [],
                'max_difficulty_sustained': df_global['max_difficulty_sustained'].tolist(),
                'burnout_risk': df_global['burnout_risk_index'].tolist(),
                'consistency': df_global['consistency_index'].tolist(),
                'summary_stats': {
                    'avg_session_accuracy': float(df_global['session_accuracy_avg'].mean()),
                    'avg_readiness': float(df_global['readiness_difficulty_score'].mean()) if 'readiness_difficulty_score' in df_global.columns else 0,
                    'avg_burnout_risk': float(df_global['burnout_risk_index'].mean()),
                    'avg_consistency': float(df_global['consistency_index'].mean()),
                    'total_sessions': len(df_global)
                }
            }

        # Identify weak and strong areas
        if 'concept_mastery_score' in df_practice.columns:
            concept_mastery = df_practice.groupby('concept_area')['concept_mastery_score'].mean() if 'concept_area' in df_practice.columns else {}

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
        if len(df_practice) >= 10:
            recent = df_practice.tail(10)
            earlier = df_practice.tail(20).head(10)

            performance_data['trends'] = {
                'accuracy_trend': 'improving' if recent['accuracy'].mean() > earlier['accuracy'].mean() else 'declining' if recent['accuracy'].mean() < earlier['accuracy'].mean() else 'stable',
                'difficulty_trend': 'increasing' if recent['current_question_difficulty'].mean() > earlier['current_question_difficulty'].mean() else 'decreasing' if recent['current_question_difficulty'].mean() < earlier['current_question_difficulty'].mean() else 'stable',
                'stress_trend': 'increasing' if recent['stress_score'].mean() > earlier['stress_score'].mean() else 'decreasing' if recent['stress_score'].mean() < earlier['stress_score'].mean() else 'stable',
                'improvement_rate': float((recent['accuracy'].mean() - earlier['accuracy'].mean()) * 100)
            }

        # Model comparison
        if performance_data['practice'] and performance_data['global']:
            performance_data['comparisons'] = {
                'practice_vs_global': {
                    'practice_accuracy': performance_data['practice']['summary_stats']['avg_accuracy'],
                    'global_readiness': performance_data['global']['summary_stats']['avg_readiness'],
                    'correlation': calculate_correlation(
                        performance_data['practice']['accuracy_over_time'][:len(performance_data['global']['readiness_scores'])],
                        performance_data['global']['readiness_scores']
                    )
                }
            }

        return jsonify({
            'success': True,
            'performance_data': performance_data,
            'updated_at': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Error getting performance metrics: {str(e)}")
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

        student_dir = os.path.join(Config.STUDENTS_DIR, student_id)
        features_dir = os.path.join(student_dir, 'features')

        # Accuracy over time chart
        practice_path = os.path.join(features_dir, 'practice_features.csv')
        if os.path.exists(practice_path):
            df = pd.read_csv(practice_path)

            # Accuracy chart
            chart_data['accuracy_chart'] = {
                'labels': list(range(len(df)))[-30:],
                'datasets': [
                    {
                        'label': 'Accuracy',
                        'data': df['accuracy'].tail(30).tolist(),
                        'borderColor': 'rgb(75, 192, 192)',
                        'tension': 0.1
                    },
                    {
                        'label': 'Moving Average (5)',
                        'data': df['accuracy'].rolling(5).mean().tail(30).tolist(),
                        'borderColor': 'rgb(255, 99, 132)',
                        'borderDash': [5, 5]
                    }
                ]
            }

            # Difficulty progression chart
            chart_data['difficulty_chart'] = {
                'labels': list(range(len(df)))[-30:],
                'datasets': [
                    {
                        'label': 'Question Difficulty',
                        'data': df['current_question_difficulty'].tail(30).tolist(),
                        'borderColor': 'rgb(153, 102, 255)',
                        'tension': 0.1
                    },
                    {
                        'label': 'Performance',
                        'data': df['accuracy'].tail(30).tolist(),
                        'borderColor': 'rgb(255, 159, 64)',
                        'yAxisID': 'y1'
                    }
                ]
            }

            # Stress and fatigue chart
            chart_data['stress_fatigue_chart'] = {
                'labels': list(range(len(df)))[-30:],
                'datasets': [
                    {
                        'label': 'Stress Level',
                        'data': df['stress_score'].tail(30).tolist(),
                        'borderColor': 'rgb(255, 99, 132)',
                        'fill': False
                    },
                    {
                        'label': 'Fatigue Index',
                        'data': df['fatigue_indicator'].tail(30).tolist(),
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

            if not df_global.empty:
                latest_readiness = df_global['readiness_difficulty_score'].iloc[-1] if 'readiness_difficulty_score' in df_global.columns else 0.5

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
        logger.error(f"Error getting chart data: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def calculate_correlation(list1, list2):
    """Calculate correlation between two lists"""
    if len(list1) != len(list2) or len(list1) < 2:
        return 0

    import numpy as np
    correlation_matrix = np.corrcoef(list1, list2)
    return float(correlation_matrix[0, 1]) if correlation_matrix.shape == (2, 2) else 0
