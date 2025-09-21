"""
Quick fix for TensorFlow/Keras compatibility issues.
"""

import subprocess
import sys

def install_tf_keras():
    """Install tf-keras to fix compatibility issues."""
    try:
        print("Installing tf-keras to fix compatibility issues...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tf-keras"])
        print("✓ tf-keras installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install tf-keras: {e}")
        return False

def install_alternative():
    """Install alternative packages without TensorFlow."""
    try:
        print("Installing alternative packages...")
        packages = [
            "torch",
            "transformers",
            "tokenizers",
            "numpy",
            "faiss-cpu"
        ]
        
        for package in packages:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        
        print("✓ Alternative packages installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install alternative packages: {e}")
        return False

if __name__ == "__main__":
    print("Deep Researcher Agent - Dependency Fix")
    print("=" * 40)
    
    choice = input("Choose fix option:\n1. Install tf-keras (recommended)\n2. Install alternative packages\nEnter choice (1 or 2): ")
    
    if choice == "1":
        if install_tf_keras():
            print("\nTry running the ingestion script again:")
            print("python deep_researcher/ingestion.py --data_path ./deep_researcher/data --output_path ./deep_researcher/storage")
    elif choice == "2":
        if install_alternative():
            print("\nTry running the ingestion script again:")
            print("python deep_researcher/ingestion.py --data_path ./deep_researcher/data --output_path ./deep_researcher/storage")
    else:
        print("Invalid choice")