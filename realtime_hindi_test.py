#!/usr/bin/env python3
"""
Real-time Azure Speech-to-Text with GPT-4o Hindi Translation Test
Optimized for continuous speech recognition and instant Hindi translation
"""

import asyncio
import os
import threading
import queue
import time
from datetime import datetime
from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk
import requests
import json
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential

# Load environment variables
load_dotenv()

class RealTimeHindiTranslator:
    def __init__(self):
        # Azure Speech Service configuration
        self.speech_key = os.getenv("AZURE_SPEECH_KEY")
        self.speech_region = os.getenv("AZURE_SPEECH_REGION")
        
        # Azure AI Inference GPT-4o configuration
        self.azure_ai_endpoint = os.getenv("AZURE_AI_ENDPOINT")
        self.azure_ai_api_key = os.getenv("AZURE_AI_API_KEY")
        self.azure_ai_model = os.getenv("AZURE_AI_MODEL", "gpt-4o")
        
        # Initialize Azure AI Inference client
        self.ai_client = None
        if (self.azure_ai_api_key and self.azure_ai_endpoint and 
            self.azure_ai_api_key not in ["your-azure-ai-api-key", "<API_KEY>"]):
            try:
                self.ai_client = ChatCompletionsClient(
                    endpoint=self.azure_ai_endpoint,
                    credential=AzureKeyCredential(self.azure_ai_api_key),
                )
                print("✅ Azure AI Inference GPT-4o client initialized")
            except Exception as e:
                print(f"⚠️ Failed to initialize Azure AI client: {e}")
        
        # Translation results queue
        self.results_queue = queue.Queue()
        self.is_listening = False
        self.recognizer = None
        
        print("🇮🇳 Real-time Hindi Translator Initialized")
        self.validate_credentials()
    
    def validate_credentials(self):
        """Validate all required credentials"""
        missing = []
        
        if not self.speech_key:
            missing.append("AZURE_SPEECH_KEY")
        if not self.speech_region:
            missing.append("AZURE_SPEECH_REGION") 
        if not self.azure_ai_api_key or self.azure_ai_api_key == "<API_KEY>":
            missing.append("AZURE_AI_API_KEY")
        if not self.azure_ai_endpoint:
            missing.append("AZURE_AI_ENDPOINT")
            
        if missing:
            print(f"❌ Missing credentials: {', '.join(missing)}")
            return False
        elif not self.ai_client:
            print("❌ Azure AI client failed to initialize")
            return False
        else:
            print("✅ All credentials validated!")
            print(f"✅ Using model: {self.azure_ai_model}")
            return True
    
    def translate_to_hindi(self, text: str) -> str:
        """Translate text to Hindi using Azure AI Inference GPT-4o"""
        try:
            if not self.ai_client:
                return "❌ Azure AI client not available"
            
            response = self.ai_client.complete(
                messages=[
                    SystemMessage(content="""You are an expert English to Hindi translator. Translate the following text to natural, fluent Hindi.
                        
                        Guidelines:
                        - Use proper Devanagari script (हिंदी)
                        - Maintain original meaning and context
                        - Use natural Hindi expressions, not literal translations
                        - For technical terms, use accepted Hindi equivalents
                        - Provide ONLY the Hindi translation, no explanations"""),
                    UserMessage(content=text)
                ],
                max_tokens=300,
                temperature=0.2,
                top_p=0.9,
                model=self.azure_ai_model
            )
            
            return response.choices[0].message.content.strip()
                
        except Exception as e:
            return f"❌ Translation failed: {str(e)}"
    
    def start_real_time_translation(self):
        """Start continuous speech recognition with real-time Hindi translation"""
        if not self.validate_credentials():
            return
            
        print("\n🎤 Starting real-time speech recognition...")
        print("🇮🇳 Translating to Hindi using GPT-4o")
        print("=" * 60)
        
        try:
            # Configure speech recognition
            speech_config = speechsdk.SpeechConfig(
                subscription=self.speech_key,
                region=self.speech_region
            )
            speech_config.speech_recognition_language = "en-US"
            speech_config.enable_dictation()
            speech_config.set_property(speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, "2000")
            
            # Use microphone
            audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
            self.recognizer = speechsdk.SpeechRecognizer(
                speech_config=speech_config,
                audio_config=audio_config
            )
            
            # Event handlers
            def recognizing_handler(evt):
                if evt.result.text.strip():
                    print(f"🎤 Recognizing: {evt.result.text.strip()}")
            
            def recognized_handler(evt):
                if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                    original_text = evt.result.text.strip()
                    if original_text:
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        print(f"\n✅ [{timestamp}] Recognized: {original_text}")
                        
                        # Translate in background thread
                        def translate():
                            print("🔄 Translating to Hindi...")
                            hindi_translation = self.translate_to_hindi(original_text)
                            print(f"🇮🇳 Hindi: {hindi_translation}")
                            print("─" * 60)
                            
                            # Store result
                            self.results_queue.put({
                                'timestamp': timestamp,
                                'original': original_text,
                                'hindi': hindi_translation
                            })
                        
                        threading.Thread(target=translate, daemon=True).start()
            
            def canceled_handler(evt):
                print(f"❌ Recognition canceled: {evt.result.cancellation_details}")
            
            # Connect handlers
            self.recognizer.recognizing.connect(recognizing_handler)
            self.recognizer.recognized.connect(recognized_handler)
            self.recognizer.canceled.connect(canceled_handler)
            
            # Start continuous recognition
            self.recognizer.start_continuous_recognition()
            self.is_listening = True
            
            print("🔴 LISTENING... Speak into your microphone!")
            print("Press Ctrl+C to stop\n")
            
            # Keep running until interrupted
            try:
                while self.is_listening:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\n⏹️ Stopping recognition...")
                self.stop_recognition()
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    def stop_recognition(self):
        """Stop speech recognition"""
        if self.recognizer:
            self.recognizer.stop_continuous_recognition()
        self.is_listening = False
        print("✅ Recognition stopped")
    
    def get_results_summary(self):
        """Get summary of all translations"""
        results = []
        while not self.results_queue.empty():
            try:
                results.append(self.results_queue.get_nowait())
            except queue.Empty:
                break
        
        if results:
            print(f"\n📊 Translation Summary ({len(results)} translations):")
            print("=" * 80)
            for result in results:
                print(f"[{result['timestamp']}]")
                print(f"🗣️  English: {result['original']}")
                print(f"🇮🇳  Hindi: {result['hindi']}")
                print("─" * 80)

def main():
    """Main function to run real-time Hindi translation"""
    print("🎤 Real-time Azure Speech → GPT-4o Hindi Translation")
    print("🚀 Optimized for continuous speech recognition")
    print("=" * 70)
    
    translator = RealTimeHindiTranslator()
    
    if not translator.validate_credentials():
        print("\n❌ Please set up your credentials in .env file")
        return
    
    print("\n💡 Instructions:")
    print("1. Speak clearly into your microphone")
    print("2. Pause briefly between sentences") 
    print("3. Press Ctrl+C to stop and see summary")
    print("4. Make sure your microphone is working\n")
    
    # Start real-time translation
    translator.start_real_time_translation()
    
    # Show summary at the end
    translator.get_results_summary()
    print("\n🎉 Real-time translation session completed!")

if __name__ == "__main__":
    main()
