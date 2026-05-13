# blueprints/student.py
from flask import Blueprint, request, jsonify, current_app
import os
import uuid
import hashlib
import json
from datetime import datetime
from werkzeug.utils import secure_filename

student_bp = Blueprint('student', __name__)


def _student_root() -> str:
    return current_app.config['STUDENTS_DIR']


def _profile_path(student_id: str) -> str:
    return os.path.join(_student_root(), student_id, 'metadata', 'profile.json')


def _find_student_id_by_user_id(user_id: str):
    if not user_id:
        return None

    students_dir = _student_root()
    if not os.path.exists(students_dir):
        return None

    for candidate in os.listdir(students_dir):
        candidate_profile = _profile_path(candidate)
        if not os.path.exists(candidate_profile):
            continue
        try:
            with open(candidate_profile, 'r') as f:
                profile = json.load(f)
            if str(profile.get('user_id', '')).strip() == str(user_id).strip():
                return candidate
        except Exception:
            continue

    return None


def _resolve_student_id(student_id_or_user_id: str):
    direct_profile = _profile_path(student_id_or_user_id)
    if os.path.exists(direct_profile):
        return student_id_or_user_id

    return _find_student_id_by_user_id(student_id_or_user_id)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'

def generate_student_id(name):
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    name_hash = hashlib.md5(name.encode()).hexdigest()[:8]
    return f"{name.replace(' ', '_').lower()}_{timestamp}_{name_hash}"

@student_bp.route('/register', methods=['POST'])
def register_student():
    """Register a new student"""
    try:
        data = request.get_json()

        if not data or 'name' not in data:
            return jsonify({'success': False, 'error': 'Name required'}), 400

        student_name = data['name'].strip()
        user_id = str(data.get('user_id', '')).strip() or None
        if not student_name:
            return jsonify({'success': False, 'error': 'Name cannot be empty'}), 400

        if user_id:
            existing_student_id = _find_student_id_by_user_id(user_id)
            if existing_student_id:
                existing_profile_path = _profile_path(existing_student_id)
                with open(existing_profile_path, 'r') as f:
                    existing_profile = json.load(f)
                return jsonify({
                    'success': True,
                    'student': {
                        'id': existing_student_id,
                        'name': existing_profile.get('name', student_name),
                        'created_at': existing_profile.get('created_at')
                    }
                }), 200

        student_id = generate_student_id(student_name)

        # Create folders
        base_folder = os.path.join(current_app.config['STUDENTS_DIR'], student_id)
        os.makedirs(os.path.join(base_folder, 'pdfs'), exist_ok=True)
        os.makedirs(os.path.join(base_folder, 'tests'), exist_ok=True)
        os.makedirs(os.path.join(base_folder, 'metadata'), exist_ok=True)
        os.makedirs(os.path.join(base_folder, 'models'), exist_ok=True)
        os.makedirs(os.path.join(base_folder, 'features'), exist_ok=True)

        # Save metadata
        metadata = {
            'student_id': student_id,
            'user_id': user_id,
            'name': student_name,
            'created_at': datetime.now().isoformat(),
            'last_active': datetime.now().isoformat(),
            'total_pdfs': 0
        }

        with open(os.path.join(base_folder, 'metadata', 'profile.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        return jsonify({
            'success': True,
            'student': {
                'id': student_id,
                'name': student_name,
                'created_at': metadata['created_at']
            }
        }), 201

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@student_bp.route('/<student_id>/profile', methods=['GET'])
def get_profile(student_id):
    """Get student profile"""
    try:
        resolved_student_id = _resolve_student_id(student_id)
        if not resolved_student_id:
            return jsonify({'success': False, 'error': 'Student not found'}), 404

        profile_path = _profile_path(resolved_student_id)

        if not os.path.exists(profile_path):
            return jsonify({'success': False, 'error': 'Student not found'}), 404

        with open(profile_path, 'r') as f:
            profile = json.load(f)

        # Get PDFs
        pdfs_folder = os.path.join(current_app.config['STUDENTS_DIR'], resolved_student_id, 'pdfs')
        pdfs = []
        if os.path.exists(pdfs_folder):
            for fname in os.listdir(pdfs_folder):
                if fname.endswith('.pdf'):
                    path = os.path.join(pdfs_folder, fname)
                    stats = os.stat(path)
                    pdfs.append({
                        'name': fname,
                        'size': stats.st_size,
                        'uploaded_at': datetime.fromtimestamp(stats.st_ctime).isoformat()
                    })

        profile['pdfs'] = pdfs
        profile['total_pdfs'] = len(pdfs)

        return jsonify({'success': True, 'profile': profile})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@student_bp.route('/<student_id>/upload-pdf', methods=['POST'])
def upload_pdf(student_id):
    """Upload PDF for student"""
    try:
        resolved_student_id = _resolve_student_id(student_id)
        if not resolved_student_id:
            return jsonify({'success': False, 'error': 'Student not found'}), 404

        student_folder = os.path.join(current_app.config['STUDENTS_DIR'], resolved_student_id)
        if not os.path.exists(student_folder):
            return jsonify({'success': False, 'error': 'Student not found'}), 404

        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Only PDF files allowed'}), 400

        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        name_parts = filename.rsplit('.', 1)
        unique_filename = f"{name_parts[0]}_{timestamp}.{name_parts[1]}"

        pdfs_folder = os.path.join(student_folder, 'pdfs')
        file_path = os.path.join(pdfs_folder, unique_filename)
        file.save(file_path)

        # Update metadata
        profile_path = os.path.join(student_folder, 'metadata', 'profile.json')
        if os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                profile = json.load(f)

            if 'pdfs' not in profile:
                profile['pdfs'] = []

            profile['pdfs'].append({
                'name': unique_filename,
                'size': os.path.getsize(file_path),
                'uploaded_at': datetime.now().isoformat()
            })
            profile['total_pdfs'] = len(profile['pdfs'])
            profile['last_active'] = datetime.now().isoformat()

            with open(profile_path, 'w') as f:
                json.dump(profile, f, indent=2)

        return jsonify({
            'success': True,
            'file': {
                'name': unique_filename,
                'size': os.path.getsize(file_path),
                'uploaded_at': datetime.now().isoformat()
            }
        }), 200

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@student_bp.route('/<student_id>/pdfs', methods=['GET'])
def get_pdfs(student_id):
    """Get list of student's PDFs"""
    try:
        resolved_student_id = _resolve_student_id(student_id)
        if not resolved_student_id:
            return jsonify({'success': True, 'pdfs': []})

        pdfs_folder = os.path.join(current_app.config['STUDENTS_DIR'], resolved_student_id, 'pdfs')

        if not os.path.exists(pdfs_folder):
            return jsonify({'success': True, 'pdfs': []})

        pdfs = []
        for fname in os.listdir(pdfs_folder):
            if fname.endswith('.pdf'):
                path = os.path.join(pdfs_folder, fname)
                stats = os.stat(path)
                pdfs.append({
                    'id': str(uuid.uuid4())[:8],
                    'name': fname,
                    'size': stats.st_size,
                    'uploaded_at': datetime.fromtimestamp(stats.st_ctime).isoformat()
                })

        pdfs.sort(key=lambda x: x['uploaded_at'], reverse=True)

        return jsonify({'success': True, 'pdfs': pdfs})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@student_bp.route('/<student_id>/pdf/<filename>', methods=['DELETE'])
def delete_pdf(student_id, filename):
    """Delete a PDF"""
    try:
        resolved_student_id = _resolve_student_id(student_id)
        if not resolved_student_id:
            return jsonify({'success': False, 'error': 'Student not found'}), 404

        file_path = os.path.join(
            current_app.config['STUDENTS_DIR'],
            resolved_student_id, 'pdfs', filename
        )

        if not os.path.exists(file_path):
            return jsonify({'success': False, 'error': 'File not found'}), 404

        os.remove(file_path)

        # Update metadata
        profile_path = os.path.join(
            current_app.config['STUDENTS_DIR'],
            resolved_student_id, 'metadata', 'profile.json'
        )
        if os.path.exists(profile_path):
            with open(profile_path, 'r') as f:
                profile = json.load(f)

            if 'pdfs' in profile:
                profile['pdfs'] = [p for p in profile['pdfs'] if p['name'] != filename]
                profile['total_pdfs'] = len(profile['pdfs'])

            with open(profile_path, 'w') as f:
                json.dump(profile, f, indent=2)

        return jsonify({'success': True, 'message': 'File deleted'})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
