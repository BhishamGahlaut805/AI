# test_llama.py
"""
Test script to verify llama-cpp-python installation with v0.2.67
"""

import sys
import os
from pathlib import Path

print("=" * 60)
print("🔍 Testing llama-cpp-python installation")
print("=" * 60)

# Check Python version
print(f"🐍 Python version: {sys.version}")
print(f"📂 Current directory: {os.getcwd()}")

try:
    import llama_cpp
    print(f"✅ llama_cpp version: {llama_cpp.__version__}")
    print(f"📁 Package location: {llama_cpp.__file__}")
except ImportError as e:
    print(f"❌ Failed to import llama_cpp: {e}")
    sys.exit(1)

try:
    from llama_cpp import Llama
    print("✅ Successfully imported Llama class")
except Exception as e:
    print(f"❌ Failed to import Llama: {e}")
    sys.exit(1)

# Check if model exists
from config import Config
model_path = Config.GGUF_MODEL_PATH
print(f"📁 Model path from config: {model_path}")

if os.path.exists(model_path):
    file_size_gb = os.path.getsize(model_path) / (1024**3)
    print(f"✅ Model file found: {file_size_gb:.2f} GB")

    # Test loading (optional - comment out if you don't want to load the model)
    try:
        print("🔄 Attempting to load model (this may take a moment)...")
        llm = Llama(
            model_path=model_path,
            n_ctx=512,  # Smaller context for testing
            n_threads=4,
            verbose=False
        )
        print("✅ Model loaded successfully!")

        # Test generation
        print("🔄 Testing generation...")
        response = llm.create_chat_completion(
            messages=[{"role": "user", "content": "Say 'Hello' in one word."}],
            max_tokens=10,
            temperature=0.7
        )
        print(f"✅ Generation test passed!")
        print(f"📝 Response: {response['choices'][0]['message']['content']}")

    except Exception as e:
        print(f"❌ Model test failed: {e}")
else:
    print(f"❌ Model file not found at: {model_path}")
    print("Please download the model first using download_gguf_model.py")

print("=" * 60)
