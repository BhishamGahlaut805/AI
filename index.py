# backend/app.py
import os

if os.getenv('TF_ENABLE_ONEDNN_OPTS', '').lower() not in {'0', '1', 'false', 'true'}:
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import uuid
import shutil
from datetime import datetime
import json
import hashlib
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

#Register the BluePrint
from BluePrints.modelBlueprint import model_bp
from BluePrints.trainingBluePrint import training_bp
from BluePrints.testBlueprint import test_bp
app.register_blueprint(model_bp, url_prefix='/api')
app.register_blueprint(training_bp, url_prefix='/api/training')
app.register_blueprint(test_bp, url_prefix='/api/test')

# Configuration
app.config['UPLOAD_FOLDER'] = 'students'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'pdf'}

# Ensure base directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def generate_student_id(name):
    """Generate a unique student ID from name and timestamp"""
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    name_hash = hashlib.md5(name.encode()).hexdigest()[:8]
    return f"{name.replace(' ', '_').lower()}_{timestamp}_{name_hash}"

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/student/register', methods=['POST'])
def register_student():
    """
    Register a new student and create their folder
    Expected JSON: { "name": "Student Name" }
    """
    try:
        data = request.get_json()

        if not data or 'name' not in data:
            return jsonify({
                'success': False,
                'error': 'Name is required'
            }), 400

        student_name = data['name'].strip()

        if not student_name:
            return jsonify({
                'success': False,
                'error': 'Name cannot be empty'
            }), 400

        # Generate unique student ID
        student_id = generate_student_id(student_name)

        # Create student folder structure
        student_folder = os.path.join(app.config['UPLOAD_FOLDER'], student_id)
        pdfs_folder = os.path.join(student_folder, 'pdfs')
        tests_folder = os.path.join(student_folder, 'tests')
        metadata_folder = os.path.join(student_folder, 'metadata')

        os.makedirs(pdfs_folder, exist_ok=True)
        os.makedirs(tests_folder, exist_ok=True)
        os.makedirs(metadata_folder, exist_ok=True)

        # Create student metadata
        metadata = {
            'student_id': student_id,
            'name': student_name,
            'created_at': datetime.now().isoformat(),
            'last_active': datetime.now().isoformat(),
            'total_pdfs': 0,
            'total_tests': 0,
            'pdfs': []
        }

        # Save metadata
        metadata_file = os.path.join(metadata_folder, 'profile.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        return jsonify({
            'success': True,
            'student': {
                'id': student_id,
                'name': student_name,
                'created_at': metadata['created_at'],
                'folders': {
                    'root': student_folder,
                    'pdfs': pdfs_folder,
                    'tests': tests_folder
                }
            }
        }), 201

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/student/<student_id>/profile', methods=['GET'])
def get_student_profile(student_id):
    """Get student profile information"""
    try:
        metadata_file = os.path.join(
            app.config['UPLOAD_FOLDER'],
            student_id,
            'metadata',
            'profile.json'
        )

        if not os.path.exists(metadata_file):
            return jsonify({
                'success': False,
                'error': 'Student not found'
            }), 404

        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        # Get list of PDFs
        pdfs_folder = os.path.join(app.config['UPLOAD_FOLDER'], student_id, 'pdfs')
        pdfs = []
        if os.path.exists(pdfs_folder):
            for filename in os.listdir(pdfs_folder):
                if filename.endswith('.pdf'):
                    file_path = os.path.join(pdfs_folder, filename)
                    stats = os.stat(file_path)
                    pdfs.append({
                        'name': filename,
                        'size': stats.st_size,
                        'uploaded_at': datetime.fromtimestamp(stats.st_ctime).isoformat(),
                        'path': file_path
                    })

        metadata['pdfs'] = pdfs
        metadata['total_pdfs'] = len(pdfs)

        return jsonify({
            'success': True,
            'profile': metadata
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/student/<student_id>/upload-pdf', methods=['POST'])
def upload_pdf(student_id):
    """Upload a PDF file for a student"""
    try:
        # Check if student exists
        student_folder = os.path.join(app.config['UPLOAD_FOLDER'], student_id)
        if not os.path.exists(student_folder):
            return jsonify({
                'success': False,
                'error': 'Student not found'
            }), 404

        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided'
            }), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': 'Only PDF files are allowed'
            }), 400

        # Secure the filename and save
        filename = secure_filename(file.filename)

        # Add timestamp to avoid duplicates
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        name_parts = filename.rsplit('.', 1)
        unique_filename = f"{name_parts[0]}_{timestamp}.{name_parts[1]}"

        # Save to student's pdfs folder
        pdfs_folder = os.path.join(student_folder, 'pdfs')
        file_path = os.path.join(pdfs_folder, unique_filename)
        file.save(file_path)

        # Update metadata
        metadata_file = os.path.join(student_folder, 'metadata', 'profile.json')
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)

            # Add PDF to metadata
            if 'pdfs' not in metadata:
                metadata['pdfs'] = []

            metadata['pdfs'].append({
                'name': unique_filename,
                'original_name': filename,
                'size': os.path.getsize(file_path),
                'uploaded_at': datetime.now().isoformat(),
                'path': file_path
            })
            metadata['total_pdfs'] = len(metadata['pdfs'])
            metadata['last_active'] = datetime.now().isoformat()

            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        return jsonify({
            'success': True,
            'file': {
                'name': unique_filename,
                'original_name': filename,
                'size': os.path.getsize(file_path),
                'uploaded_at': datetime.now().isoformat()
            }
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/student/<student_id>/pdfs', methods=['GET'])
def get_student_pdfs(student_id):
    """Get list of PDFs for a student"""
    try:
        pdfs_folder = os.path.join(app.config['UPLOAD_FOLDER'], student_id, 'pdfs')

        if not os.path.exists(pdfs_folder):
            return jsonify({
                'success': True,
                'pdfs': []
            })

        pdfs = []
        for filename in os.listdir(pdfs_folder):
            if filename.endswith('.pdf'):
                file_path = os.path.join(pdfs_folder, filename)
                stats = os.stat(file_path)
                pdfs.append({
                    'id': str(uuid.uuid4())[:8],
                    'name': filename,
                    'size': stats.st_size,
                    'size_formatted': format_file_size(stats.st_size),
                    'uploaded_at': datetime.fromtimestamp(stats.st_ctime).isoformat(),
                    'uploaded_at_formatted': datetime.fromtimestamp(stats.st_ctime).strftime('%B %d, %Y %H:%M')
                })

        # Sort by upload date (newest first)
        pdfs.sort(key=lambda x: x['uploaded_at'], reverse=True)

        return jsonify({
            'success': True,
            'pdfs': pdfs
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/student/<student_id>/pdf/<filename>', methods=['DELETE'])
def delete_pdf(student_id, filename):
    """Delete a PDF file"""
    try:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], student_id, 'pdfs', filename)

        if not os.path.exists(file_path):
            return jsonify({
                'success': False,
                'error': 'File not found'
            }), 404

        # Delete the file
        os.remove(file_path)

        # Update metadata
        metadata_file = os.path.join(app.config['UPLOAD_FOLDER'], student_id, 'metadata', 'profile.json')
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)

            if 'pdfs' in metadata:
                metadata['pdfs'] = [p for p in metadata['pdfs'] if p['name'] != filename]
                metadata['total_pdfs'] = len(metadata['pdfs'])

            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        return jsonify({
            'success': True,
            'message': 'File deleted successfully'
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def format_file_size(size):
    """Format file size in human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5500)
