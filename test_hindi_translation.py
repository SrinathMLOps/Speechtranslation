#!/usr/bin/env python3
"""
Test script for real-time Azure Speech-to-Text with Hindi translation
"""

import asyncio
import os
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk
import requests
import json

# Load environment variables
load_dotenv()

class HindiTranslationTester:
    def __init__(self):
        self.speech_key = os.getenv("AZURE_SPEECH_KEY")
        self.speech_region = os.getenv("AZURE_SPEECH_REGION")
        self.ai_foundry_endpoint = os.getenv("AI_FOUNDRY_ENDPOINT")
        self.ai_foundry_api_key = os.getenv("AI_FOUNDRY_API_KEY")
        
    def test_credentials(self):
        """Test if all credentials are properly set"""
        print("🔍 Testing credentials...")
        
        missing = []
        if not self.speech_key or self.speech_key == "your-azure-speech-key":
            missing.append("AZURE_SPEECH_KEY")
        if not self.speech_region or self.speech_region == "your-region":
            missing.append("AZURE_SPEECH_REGION")
        if not self.ai_foundry_api_key or self.ai_foundry_api_key == "your-ai-foundry-api-key":
            missing.append("AI_FOUNDRY_API_KEY")
        if not self.ai_foundry_endpoint or "your-ai-foundry-endpoint" in self.ai_foundry_endpoint:
            missing.append("AI_FOUNDRY_ENDPOINT")
            
        if missing:
            print(f"❌ Missing credentials: {', '.join(missing)}")
            return False
        else:
            print("✅ All credentials are set!")
            return True
    
    def test_speech_recognition(self):
        """Test Azure Speech Service with microphone"""
        print("\n🎤 Testing Speech Recognition...")
        print("Say something in English (you have 5 seconds)...")
        
        try:
            speech_config = speechsdk.SpeechConfig(
                subscription=self.speech_key,
                region=self.speech_region
            )
            speech_config.speech_recognition_language = "en-US"
            
            audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
            recognizer = speechsdk.SpeechRecognizer(
                speech_config=speech_config,
                audio_config=audio_config
            )
            
            result = recognizer.recognize_once_async().get()
            
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                print(f"✅ Recognized: '{result.text}'")
                return result.text
            elif result.reason == speechsdk.ResultReason.NoMatch:
                print("❌ No speech recognized")
                return None
            else:
                print(f"❌ Recognition failed: {result.reason}")
                return None
                
        except Exception as e:
            print(f"❌ Speech recognition error: {e}")
            return None
    
    def test_hindi_translation(self, text):
        """Test GPT-4o Hindi translation"""
        if not text:
            text = "Hello, how are you today?"
            
        print(f"\n🔄 Testing Hindi translation for: '{text}'")
        
        try:
            payload = {
                "messages": [
                    {
                        "role": "system", 
                        "content": "Translate the following text to Hindi. Provide only the translation, no explanations."
                    },
                    {
                        "role": "user", 
                        "content": text
                    }
                ],
                "max_tokens": 500,
                "temperature": 0.1
            }
            
            headers = {
                "Content-Type": "application/json",
                "api-key": self.ai_foundry_api_key
            }
            
            response = requests.post(
                self.ai_foundry_endpoint,
                json=payload,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                translation = result["choices"][0]["message"]["content"].strip()
                print(f"✅ Hindi translation: '{translation}'")
                return translation
            else:
                print(f"❌ Translation API error ({response.status_code}): {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Translation error: {e}")
            return None
    
    def test_hindi_speech_synthesis(self, hindi_text):
        """Test Hindi text-to-speech"""
        if not hindi_text:
            hindi_text = "नमस्ते, आप कैसे हैं?"
            
        print(f"\n🔊 Testing Hindi speech synthesis for: '{hindi_text}'")
        
        try:
            speech_config = speechsdk.SpeechConfig(
                subscription=self.speech_key,
                region=self.speech_region
            )
            speech_config.speech_synthesis_voice_name = "hi-IN-SwaraNeural"
            
            synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config)
            result = synthesizer.speak_text_async(hindi_text).get()
            
            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                print("✅ Hindi speech synthesis successful!")
                return True
            else:
                print(f"❌ Speech synthesis failed: {result.reason}")
                return False
                
        except Exception as e:
            print(f"❌ Speech synthesis error: {e}")
            return False
    
    def run_full_test(self):
        """Run complete end-to-end test"""
        print("🚀 Starting Hindi Translation Test Suite")
        print("=" * 50)
        
        # Test 1: Credentials
        if not self.test_credentials():
            return False
        
        # Test 2: Speech Recognition
        recognized_text = self.test_speech_recognition()
        
        # Test 3: Hindi Translation
        if recognized_text:
            hindi_translation = self.test_hindi_translation(recognized_text)
        else:
            # Use fallback text for translation test
            hindi_translation = self.test_hindi_translation("Hello, this is a test.")
        
        # Test 4: Hindi Speech Synthesis
        if hindi_translation:
            self.test_hindi_speech_synthesis(hindi_translation)
        else:
            # Use fallback Hindi text
            self.test_hindi_speech_synthesis("नमस्ते, यह एक परीक्षण है।")
        
        print("\n" + "=" * 50)
        print("🎉 Test suite completed!")
        return True

if __name__ == "__main__":
    tester = HindiTranslationTester()
    tester.run_full_test()