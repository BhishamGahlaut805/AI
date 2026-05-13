# app.py
import os
import logging
import time
from flask import Flask, jsonify, request, g
from flask_cors import CORS
from datetime import datetime

# Set TensorFlow environment variables BEFORE importing tensorflow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'    # Reduce TensorFlow logging
os.environ['TF_CPP_MIN_VLOG_LEVEL'] = '0'   # Disable verbose logging

# Suppress Hugging Face and Sentence Transformers HTTP logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("filelock").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

from config import Config
from services.llm_service import LLMService
from services.embedding_service import EmbeddingService
from services.rag_service import RAGService

# Import blueprints
from blueprints.student import student_bp
from blueprints.test import test_bp
from blueprints.training import training_bp
from blueprints.model1 import models_bp  # Fixed import name (was model1)

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # CORS
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Setup logging - configure once at app level
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Set custom levels for noisy loggers
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    # Initialize core services with error handling
    try:
        app.llm_service = LLMService(config_class)
        app.embedding_service = EmbeddingService(config_class)
        app.rag_service = RAGService(config_class, app.llm_service, app.embedding_service)
        app.logger.info(" All services initialized successfully")
    except Exception as e:
        app.logger.error(f"❌ Failed to initialize services: {e}")
        # Don't crash, but log error - services will be initialized on demand

    # Register blueprints
    app.register_blueprint(student_bp, url_prefix='/api/student')
    app.register_blueprint(test_bp, url_prefix='/api/test')
    app.register_blueprint(training_bp, url_prefix='/api/training')
    app.register_blueprint(models_bp, url_prefix='/api/models')

    @app.before_request
    def _debug_request_log():
        g._debug_request_start = time.perf_counter()
        print(
            f"[ROUTE DEBUG] --> {request.method} {request.path} "
            f"args={dict(request.args)} "
            f"json_keys={list((request.get_json(silent=True) or {}).keys()) if request.is_json else []}",
            flush=True,
        )

    @app.after_request
    def _debug_response_log(response):
        start = getattr(g, '_debug_request_start', None)
        elapsed_ms = int((time.perf_counter() - start) * 1000) if start is not None else -1
        print(
            f"[ROUTE DEBUG] <-- {request.method} {request.path} "
            f"status={response.status_code} elapsed_ms={elapsed_ms}",
            flush=True,
        )
        return response

    @app.teardown_request
    def _debug_exception_log(error=None):
        if error is not None:
            print(
                f"[ROUTE DEBUG] !! {request.method} {request.path} error={error}",
                flush=True,
            )

    @app.route('/api/health', methods=['GET'])
    def health():
        """Health check endpoint"""
        return jsonify({
            'success': True,
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'model': 'Mistral-7B-Q5_K_M',
            'services': {
                'llm': app.llm_service.initialized if hasattr(app, 'llm_service') else False,
                'embeddings': app.embedding_service.initialized if hasattr(app, 'embedding_service') else False,
                'rag': app.rag_service.initialized if hasattr(app, 'rag_service') else False
            }
        })

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

    @app.errorhandler(500)
    def internal_error(error):
        app.logger.error(f"Internal server error: {error}")
        return jsonify({'success': False, 'error': 'Internal server error'}), 500

    return app

if __name__ == '__main__':
    try:
        import flask.cli as flask_cli

        flask_cli.show_server_banner = lambda *args, **kwargs: None
    except Exception:
        pass

    app = create_app()
    # In production, set debug=False
    app.run(debug=True, host='0.0.0.0', port=5500, use_reloader=False)
