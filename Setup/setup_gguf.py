#!/usr/bin/env python
"""
Setup script for GGUF model environment
"""

import os
import subprocess
import sys

def main():
    print("=" * 60)
    print("🚀 Setting up GGUF Model Environment")
    print("=" * 60)

    # Step 1: Install required packages
    print("\n📦 Step 1: Installing required packages...")
    packages = [
        "llama-cpp-python",
        "tqdm",
        "requests",
        "python-dotenv"
    ]

    for package in packages:
        print(f"   Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

    # Step 2: Create directories
    print("\n📁 Step 2: Creating directories...")
    os.makedirs("D:/models", exist_ok=True)
    os.makedirs("../AI/students", exist_ok=True)
    os.makedirs("../AI/temp", exist_ok=True)
    print("   ✅ Directories created")

    # Step 3: Download model
    print("\n📥 Step 3: Downloading Mistral-7B Q5_K_M model (5.13 GB)")
    print("   Run: python download_gguf_model.py")
    print("   This will download the model to D:/models/")

    # Step 4: Create .env file if not exists
    if not os.path.exists(".env"):
        print("\n🔧 Step 4: Creating .env file...")
        with open(".env", "w") as f:
            f.write("""# GGUF Model Settings
GGUF_MODEL_PATH=D:/models/mistral-7b-instruct-v0.2.Q5_K_M.gguf
MODELS_DIR=D:/models

# Pinecone Settings (add your keys)
PINECONE_API_KEY=your_pinecone_key_here
PINECONE_ENVIRONMENT=your_environment
PINECONE_INDEX_NAME=question-bank

# Gemini Settings (fallback)
GEMINI_API_KEY=your_gemini_key_here

# Paths
STUDENTS_BASE_DIR=./students
TEMP_DIR=./temp

# Model Parameters
CONTEXT_SIZE=2048
MAX_TOKENS=512
TEMPERATURE=0.7
CPU_THREADS=8
""")
        print("   ✅ .env file created - please add your API keys")

    print("\n" + "=" * 60)
    print("✅ Setup complete!")
    print("\nNext steps:")
    print("1. Run: python download_gguf_model.py")
    print("2. Add your API keys to .env file")
    print("3. Run: python app.py")
    print("=" * 60)

if __name__ == "__main__":
    main()
