#!/usr/bin/env python
"""
Download script for Mistral-7B Q5_K_M GGUF model (5.13 GB)
"""

import os
import sys
import logging
import requests
from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configuration
MODEL_URL = "https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q5_K_M.gguf"
MODEL_SIZE_GB = 5.13
DEFAULT_MODEL_DIR = "D:/models"
MODEL_FILENAME = "mistral-7b-instruct-v0.2.Q5_K_M.gguf"


def download_file(url: str, destination: str, expected_size_gb: float = None):
    """
    Download file with progress bar.

    Args:
        url: File URL
        destination: Local destination path
        expected_size_gb: Expected size in GB for verification
    """
    # Check if file already exists
    if os.path.exists(destination):
        file_size_gb = os.path.getsize(destination) / (1024**3)
        if expected_size_gb and abs(file_size_gb - expected_size_gb) < 0.1:
            logger.info(f"✅ Model already exists at {destination} ({file_size_gb:.2f} GB)")
            return True
        else:
            logger.info(f"📦 Existing file size ({file_size_gb:.2f} GB) doesn't match expected ({expected_size_gb:.2f} GB). Redownloading...")

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(destination), exist_ok=True)

    logger.info(f"📥 Downloading Mistral-7B Q5_K_M model ({MODEL_SIZE_GB} GB)")
    logger.info(f"🔗 URL: {url}")
    logger.info(f"💾 Destination: {destination}")
    logger.info("⏳ This will take 10-30 minutes depending on your internet speed...")

    try:
        # Start download with progress bar
        response = requests.get(url, stream=True)
        response.raise_for_status()

        # Get total file size
        total_size = int(response.headers.get('content-length', 0))

        # Download with progress bar
        with open(destination, 'wb') as file:
            with tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                desc=MODEL_FILENAME,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    file.write(chunk)
                    pbar.update(len(chunk))

        # Verify download
        actual_size_gb = os.path.getsize(destination) / (1024**3)
        logger.info(f"✅ Download complete! File size: {actual_size_gb:.2f} GB")

        if expected_size_gb and abs(actual_size_gb - expected_size_gb) > 0.1:
            logger.warning(f"⚠️ Warning: File size ({actual_size_gb:.2f} GB) differs from expected ({expected_size_gb:.2f} GB)")

        return True

    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Download failed: {e}")
        if os.path.exists(destination):
            os.remove(destination)
        return False
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")
        return False


def check_disk_space(path: str, required_gb: float) -> bool:
    """Check if there's enough disk space."""
    try:
        import shutil
        total, used, free = shutil.disk_usage(path)
        free_gb = free // (2**30)

        logger.info(f"💿 Drive {path}: {free_gb} GB free space")

        if free_gb < required_gb + 1:  # Add 1GB buffer
            logger.error(f"❌ Insufficient disk space. Need at least {required_gb + 1:.0f} GB free.")
            return False
        return True
    except Exception as e:
        logger.warning(f"⚠️ Could not check disk space: {e}")
        return True


def main():
    """Main download function."""
    print("=" * 60)
    print("🤖 Mistral-7B Q5_K_M GGUF Model Downloader")
    print("=" * 60)

    # Get model directory from environment or use default
    model_dir = os.getenv('MODELS_DIR', DEFAULT_MODEL_DIR)
    model_path = os.path.join(model_dir, MODEL_FILENAME)

    # Check disk space
    if not check_disk_space(model_dir, MODEL_SIZE_GB):
        sys.exit(1)

    # Download model
    success = download_file(MODEL_URL, model_path, MODEL_SIZE_GB)

    if success:
        print("\n" + "=" * 60)
        print("✅ Model downloaded successfully!")
        print(f"📁 Model path: {model_path}")
        print(f"📊 Model size: {MODEL_SIZE_GB} GB")
        print("\n📝 Next steps:")
        print("1. Update your .env file with:")
        print(f"   GGUF_MODEL_PATH={model_path}")
        print("2. Install llama-cpp-python:")
        print("   pip install llama-cpp-python")
        print("3. Run your Flask app:")
        print("   python app.py")
        print("=" * 60)
    else:
        print("\n❌ Download failed. Please check your internet connection and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
    