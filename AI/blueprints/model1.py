# blueprints/models.py
from flask import Blueprint, request, jsonify, current_app
import os
import logging
import json
from datetime import datetime
import shutil

from models.lstsm_models import PracticeLSTM, GlobalLSTM

models_bp = Blueprint('models', __name__)
logger = logging.getLogger(__name__)

# Cache loaded models
model_cache = {}

@models_bp.route('/info/<student_id>', methods=['GET'])
def get_model_info(student_id):
    """Get information about student's models"""
    try:
        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        info = {
            'practice': {'exists': False},
            'global': {'exists': False}
        }

        # Practice model
        practice_path = os.path.join(models_dir, 'practice_model.h5')
        if os.path.exists(practice_path):
            stats = os.stat(practice_path)
            info['practice'] = {
                'exists': True,
                'size': stats.st_size,
                'size_formatted': _format_size(stats.st_size),
                'last_trained': datetime.fromtimestamp(stats.st_mtime).isoformat(),
                'created': datetime.fromtimestamp(stats.st_ctime).isoformat()
            }

            meta_path = os.path.join(models_dir, 'practice_metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    info['practice']['metadata'] = json.load(f)

        # Global model
        global_path = os.path.join(models_dir, 'global_model.h5')
        if os.path.exists(global_path):
            stats = os.stat(global_path)
            info['global'] = {
                'exists': True,
                'size': stats.st_size,
                'size_formatted': _format_size(stats.st_size),
                'last_trained': datetime.fromtimestamp(stats.st_mtime).isoformat(),
                'created': datetime.fromtimestamp(stats.st_ctime).isoformat()
            }

            meta_path = os.path.join(models_dir, 'global_metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    info['global']['metadata'] = json.load(f)

        return jsonify({
            'success': True,
            'student_id': student_id,
            'models': info
        })

    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@models_bp.route('/practice/reset/<student_id>', methods=['POST'])
def reset_practice_model(student_id):
    """Reset the practice model (start fresh)"""
    try:
        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        # Clear cache
        cache_key = f"{student_id}_practice"
        if cache_key in model_cache:
            del model_cache[cache_key]

        # Create backup
        backup_dir = os.path.join(models_dir, 'backups')
        os.makedirs(backup_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_created = False

        # Backup existing files
        files = ['practice_model.h5', 'practice_scaler_X.pkl',
                 'practice_scaler_y.pkl', 'practice_metadata.json']

        for file in files:
            src = os.path.join(models_dir, file)
            if os.path.exists(src):
                dst = os.path.join(backup_dir, f"{file.replace('.h5', '')}_{timestamp}.h5")
                shutil.copy2(src, dst)
                backup_created = True
                os.remove(src)

        # Create fresh model
        fresh_model = PracticeLSTM()
        fresh_model.build_model()
        fresh_model.save(models_dir)

        # Log reset
        reset_log = {
            'student_id': student_id,
            'reset_at': datetime.now().isoformat(),
            'reason': 'User requested reset',
            'backup_created': backup_created,
            'backup_timestamp': timestamp if backup_created else None
        }

        log_path = os.path.join(models_dir, 'reset_log.json')
        reset_logs = []
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                reset_logs = json.load(f)

        reset_logs.append(reset_log)

        with open(log_path, 'w') as f:
            json.dump(reset_logs, f, indent=2)

        return jsonify({
            'success': True,
            'message': 'Practice model reset successfully',
            'reset_at': reset_log['reset_at'],
            'backup_created': backup_created
        })

    except Exception as e:
        logger.error(f"Error resetting practice model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@models_bp.route('/global/reset/<student_id>', methods=['POST'])
def reset_global_model(student_id):
    """Reset the global model (start fresh)"""
    try:
        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        # Clear cache
        cache_key = f"{student_id}_global"
        if cache_key in model_cache:
            del model_cache[cache_key]

        # Create backup
        backup_dir = os.path.join(models_dir, 'backups')
        os.makedirs(backup_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_created = False

        # Backup existing files
        files = ['global_model.h5', 'global_scaler_X.pkl',
                 'global_scaler_y.pkl', 'global_metadata.json']

        for file in files:
            src = os.path.join(models_dir, file)
            if os.path.exists(src):
                dst = os.path.join(backup_dir, f"{file.replace('.h5', '')}_{timestamp}.h5")
                shutil.copy2(src, dst)
                backup_created = True
                os.remove(src)

        # Create fresh model
        fresh_model = GlobalLSTM()
        fresh_model.build_model()
        fresh_model.save(models_dir)

        return jsonify({
            'success': True,
            'message': 'Global model reset successfully',
            'reset_at': datetime.now().isoformat(),
            'backup_created': backup_created
        })

    except Exception as e:
        logger.error(f"Error resetting global model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@models_bp.route('/practice/streak/<student_id>', methods=['GET'])
def get_practice_streak_info(student_id):
    """Get information about practice streak"""
    try:
        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')

        streak_info = {
            'current_streak_exists': os.path.exists(os.path.join(models_dir, 'practice_model.h5')),
            'reset_history': [],
            'total_resets': 0,
            'last_reset': None,
            'training_history': []
        }

        # Load reset history
        reset_path = os.path.join(models_dir, 'reset_log.json')
        if os.path.exists(reset_path):
            with open(reset_path, 'r') as f:
                resets = json.load(f)
                streak_info['reset_history'] = resets
                streak_info['total_resets'] = len(resets)
                if resets:
                    streak_info['last_reset'] = resets[-1]['reset_at']

        # Load training history
        meta_path = os.path.join(models_dir, 'practice_metadata.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
                streak_info['training_history'] = metadata.get('training_history', [])
                streak_info['total_training_sessions'] = len(metadata.get('training_history', []))

        return jsonify({
            'success': True,
            'streak_info': streak_info
        })

    except Exception as e:
        logger.error(f"Error getting streak info: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@models_bp.route('/export/<student_id>/<model_type>', methods=['GET'])
def export_model(student_id, model_type):
    """Export model files as download"""
    try:
        if model_type not in ['practice', 'global']:
            return jsonify({
                'success': False,
                'error': "model_type must be 'practice' or 'global'"
            }), 400

        models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')
        model_path = os.path.join(models_dir, f'{model_type}_model.h5')

        if not os.path.exists(model_path):
            return jsonify({
                'success': False,
                'error': f'{model_type} model not found'
            }), 404

        from flask import send_file
        return send_file(
            model_path,
            as_attachment=True,
            download_name=f'{student_id}_{model_type}_model.h5',
            mimetype='application/octet-stream'
        )

    except Exception as e:
        logger.error(f"Error exporting model: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def _load_practice_model(student_id):
    """Load practice model with caching"""
    cache_key = f"{student_id}_practice"

    if cache_key in model_cache:
        return model_cache[cache_key]

    models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')
    model_path = os.path.join(models_dir, 'practice_model.h5')

    if not os.path.exists(model_path):
        return None

    try:
        model = PracticeLSTM()
        model.load(models_dir)
        model_cache[cache_key] = model
        return model
    except Exception as e:
        logger.error(f"Error loading practice model: {e}")
        return None

def _load_global_model(student_id):
    """Load global model with caching"""
    cache_key = f"{student_id}_global"

    if cache_key in model_cache:
        return model_cache[cache_key]

    models_dir = os.path.join(current_app.config['STUDENTS_DIR'], student_id, 'models')
    model_path = os.path.join(models_dir, 'global_model.h5')

    if not os.path.exists(model_path):
        return None

    try:
        model = GlobalLSTM()
        model.load(models_dir)
        model_cache[cache_key] = model
        return model
    except Exception as e:
        logger.error(f"Error loading global model: {e}")
        return None

def _format_size(size_bytes):
    """Format file size"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"
