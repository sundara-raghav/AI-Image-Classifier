#!/usr/bin/env python3
"""
AI Image Classifier - Setup and Run Script
"""

import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

def install_requirements():
    """Install required packages"""
    print("Installing requirements...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-r",
        str(PROJECT_ROOT / "requirements.txt")
    ])

def train_model():
    """Train the model"""
    print("Training model...")
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "model" / "train_model.py")
    ], cwd=PROJECT_ROOT)

def run_app():
    """Run the Flask application"""
    print("Starting Flask application...")
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "backend" / "app.py")
    ], cwd=PROJECT_ROOT)

def main():
    """Main function"""
    print("🔍 AI Image Classifier Setup")
    print("=" * 40)
    
    choice = input("""
Choose an option:
1. Install requirements only
2. Train model only
3. Run application only
4. Full setup (install + train + run)
5. Quick start (run app with existing model)

Enter choice (1-5): """).strip()
    
    if choice == "1":
        install_requirements()
    elif choice == "2":
        train_model()
    elif choice == "3":
        run_app()
    elif choice == "4":
        install_requirements()
        train_model()
        run_app()
    elif choice == "5":
        run_app()
    else:
        print("Invalid choice!")
        return
    
    print("\n✅ Setup complete!")
    print("🌐 Open http://localhost:5000 in your browser")

if __name__ == "__main__":
    main()