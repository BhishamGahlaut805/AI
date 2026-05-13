# config.py
import os
from dotenv import load_dotenv

load_dotenv()


def _resolve_students_dir() -> str:
    base_dir = os.path.dirname(__file__)
    default_students_dir = os.path.join(base_dir, 'students')
    configured_students_dir = os.getenv('STUDENTS_BASE_DIR')
    prefer_local = os.getenv('STUDENTS_DIR_PREFER_LOCAL', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}

    if prefer_local and os.path.isdir(default_students_dir):
        return default_students_dir

    if configured_students_dir:
        resolved = configured_students_dir
        if not os.path.isabs(resolved):
            resolved = os.path.normpath(os.path.join(base_dir, resolved))
    else:
        resolved = default_students_dir

    if not os.path.exists(resolved) and os.path.exists(default_students_dir):
        return default_students_dir

    try:
        if (
            os.path.exists(default_students_dir)
            and os.path.isdir(default_students_dir)
            and os.path.isdir(resolved)
            and not os.listdir(resolved)
            and os.listdir(default_students_dir)
        ):
            return default_students_dir
    except Exception:
        pass

    return resolved

class Config:
    # API Keys
    PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
    PINECONE_ENVIRONMENT = os.getenv('PINECONE_ENVIRONMENT')
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

    # Hugging Face Settings - Using GGUF Q5_K_M model
    HF_TOKEN = os.getenv('HF_TOKEN')
    # GGUF model configuration
    GGUF_MODEL_PATH = os.getenv('GGUF_MODEL_PATH', 'D:/models/mistral-7b-instruct-v0.2.Q5_K_M.gguf')
    GGUF_MODEL_URL = "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q5_K_M.gguf"
    GGUF_MODEL_SIZE_GB = 5.13

    # LLM Settings
    CONTEXT_SIZE = 2048
    MAX_TOKENS = 512
    TEMPERATURE = 0.7
    TOP_P = 0.95
    TOP_K = 40
    REPETITION_PENALTY = 1.1
    CPU_THREADS = os.cpu_count() or 4  # Use all available CPU threads

    # Pinecone Settings
    PINECONE_INDEX_NAME = os.getenv('PINECONE_INDEX_NAME', 'question-bank')
    PINECONE_DIMENSION = int(os.getenv('PINECONE_DIMENSION', '768'))
    PINECONE_METRIC = 'cosine'
    PINECONE_CLOUD = os.getenv('PINECONE_CLOUD', 'aws')
    PINECONE_REGION = os.getenv('PINECONE_REGION', 'us-east-1')

    # Embedding Settings
    EMBEDDING_PROVIDER = os.getenv('EMBEDDING_PROVIDER', 'sentence-transformers')
    SENTENCE_TRANSFORMER_MODEL = os.getenv('SENTENCE_TRANSFORMER_MODEL', 'all-MiniLM-L6-v2')

    # Gemini Settings (fallback)
    GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash-lite')
    GEMINI_EMBEDDING_MODEL = 'models/text-embedding-004'
    EMBEDDING_MODELS = [
        'models/text-embedding-004',
        'models/embedding-001',
        'text-embedding-004',
        'embedding-001'
    ]
    GEMINI_MAX_REQUESTS_PER_MINUTE = int(os.getenv('GEMINI_MAX_REQUESTS_PER_MINUTE', '55'))
    GEMINI_QUOTA_COOLDOWN_SECONDS = int(os.getenv('GEMINI_QUOTA_COOLDOWN_SECONDS', '20'))

    # Document Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    SUPPORTED_EXTENSIONS = ['.pdf', '.txt', '.md']

    # Question Generation
    BATCH_SIZE_PRACTICE = 2
    BATCH_SIZE_REAL = 10
    MIN_QUESTIONS_FOR_TRAINING = 50

    # LSTM Training Settings
    PRACTICE_FEATURES = [
        'accuracy', 'normalized_response_time', 'rolling_time_variance',
        'answer_change_count', 'stress_score', 'confidence_index',
        'concept_mastery_score', 'current_question_difficulty',
        'consecutive_correct_streak', 'fatigue_indicator',
        'focus_loss_frequency', 'preferred_difficulty_offset'
    ]
    PRACTICE_TARGET = 'next_difficulty'
    PRACTICE_SEQUENCE_LENGTH = 10

    GLOBAL_FEATURES = [
        'session_accuracy_avg', 'avg_solved_difficulty', 'max_difficulty_sustained',
        'performance_trend_slope', 'retention_score', 'burnout_risk_index',
        'stress_trend_slope', 'concept_coverage_ratio', 'high_difficulty_accuracy',
        'consistency_index', 'avg_response_time_trend', 'serious_test_performance_score'
    ]
    GLOBAL_TARGET = 'readiness_difficulty_score'
    GLOBAL_SEQUENCE_LENGTH = 5

    # Training Settings
    EPOCHS = 100
    BATCH_SIZE = 32
    TEST_SPLIT = 0.2
    VALIDATION_SPLIT = 0.2

    # Paths
    STUDENTS_BASE_DIR = _resolve_students_dir()
    STUDENTS_DIR = STUDENTS_BASE_DIR
    TEMP_DIR = os.getenv('TEMP_DIR', './temp')
    MODELS_DIR = os.getenv('MODELS_DIR', 'D:/models')

    # Create directories
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(STUDENTS_BASE_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
