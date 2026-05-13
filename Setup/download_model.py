"""
Script to download Mistral-7B model to D: drive.
Run this once before starting the Flask app.
"""

import os
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_model():
    """Download Mistral-7B model to D: drive cache."""

    # Get configuration
    model_name = os.getenv('HF_CHAT_MODEL', 'mistralai/Mistral-7B-Instruct-v0.2')
    cache_dir = os.getenv('HF_CACHE_DIR', 'D:/hf_cache')
    token = os.getenv('HF_TOKEN')

    if not token:
        logger.error("❌ HF_TOKEN not found in environment. Please set it in .env file.")
        return False

    logger.info("=" * 60)
    logger.info(f"📥 Downloading model: {model_name}")
    logger.info(f"💾 Cache directory: {cache_dir}")
    logger.info(f"📊 Model size: ~14-16 GB")
    logger.info("=" * 60)

    # Check available space on D: drive
    import shutil
    total, used, free = shutil.disk_usage("D:/")
    free_gb = free // (2**30)

    logger.info(f"💿 D: drive free space: {free_gb} GB")

    if free_gb < 20:
        logger.warning("⚠️  Less than 20GB free space on D: drive. Download may fail.")
        proceed = input("Continue anyway? (y/n): ")
        if proceed.lower() != 'y':
            return False

    try:
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)

        # Set environment variable for Hugging Face cache
        os.environ['HF_HOME'] = cache_dir
        os.environ['TRANSFORMERS_CACHE'] = os.path.join(cache_dir, 'transformers')
        os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(cache_dir, 'hub')

        logger.info("📥 Step 1/3: Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=token,
            cache_dir=cache_dir,
            trust_remote_code=True
        )
        logger.info("✅ Tokenizer downloaded successfully")

        logger.info("📥 Step 2/3: Downloading model (this will take 30-60 minutes)...")
        logger.info("   The model is ~14GB. Please be patient.")

        # Download model with progress display
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=token,
            cache_dir=cache_dir,
            trust_remote_code=True,
            torch_dtype="auto",
            low_cpu_mem_usage=True
        )

        logger.info("✅ Model downloaded successfully!")

        # Show cache location
        logger.info("=" * 60)
        logger.info(f"✅ Model saved to: {cache_dir}")
        logger.info("📁 Cache structure:")
        logger.info(f"   - {os.path.join(cache_dir, 'models--mistralai--Mistral-7B-Instruct-v0.2')}")
        logger.info("=" * 60)

        # Test loading
        logger.info("🔍 Step 3/3: Testing model loading from cache...")
        test_tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        test_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            device_map="auto"
        )
        logger.info("✅ Model test successful!")
        logger.info("🎉 Model is ready to use!")

        # Show next steps
        logger.info("=" * 60)
        logger.info("📝 Next Steps:")
        logger.info("1. Start your Flask app: python app.py")
        logger.info("2. The model will load from cache (no download)")
        logger.info("3. First load will take 2-5 minutes to initialize")
        logger.info("4. Subsequent loads will be faster")
        logger.info("=" * 60)

        return True

    except Exception as e:
        logger.error(f"❌ Error downloading model: {str(e)}", exc_info=True)
        return False

if __name__ == "__main__":
    download_model()
    