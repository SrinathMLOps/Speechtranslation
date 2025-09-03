#!/usr/bin/env python3
"""
Setup script for Azure Speech AI Translator
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def check_env_file():
    """Check if .env file exists and has required variables"""
    if not os.path.exists(".env"):
        print("⚠️  .env file not found!")
        print("📝 Creating template .env file...")
        
        template = """# Azure Speech Service Configuration
AZURE_SPEECH_KEY=your-azure-speech-key
AZURE_SPEECH_REGION=your-region

# Azure OpenAI Configuration  
AZURE_OPENAI_KEY=your-openai-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4

# Instructions:
# 1. Replace the placeholder values with your actual Azure credentials
# 2. Get Azure Speech Service key and region from Azure portal
# 3. Get Azure OpenAI key, endpoint, and deployment name from Azure portal
# 4. Save this file and run the application
"""
        
        with open(".env", "w") as f:
            f.write(template)
        
        print("✅ Template .env file created!")
        print("🔧 Please edit .env file with your Azure credentials before running the app")
        return False
    else:
        print("✅ .env file found")
        return True

def main():
    print("🎤 Azure Speech AI Translator Setup")
    print("=" * 50)
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Check environment file
    env_ok = check_env_file()
    
    print("\n🎉 Setup complete!")
    
    if env_ok:
        print("🚀 Run the application with: python app.py")
    else:
        print("🔧 Please configure your .env file first, then run: python app.py")
    
    return True

if __name__ == "__main__":
    main()