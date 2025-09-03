"""
Azure Speech Translation Application with AI Foundry Integration
Uses Azure Speech Service for speech recognition and AI Foundry for translation
"""

import asyncio
import gradio as gr
import azure.cognitiveservices.speech as speechsdk
from typing import Optional, Tuple, List
import json
import os
from datetime import datetime
import threading
import queue
import time
import concurrent.futures
from dotenv import load_dotenv
import aiohttp
import requests
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential

# Load environment variables from .env file
load_dotenv()

class AzureSpeechTranslator:
    def __init__(self):
        # Azure Speech Service configuration
        self.speech_key = os.getenv("AZURE_SPEECH_KEY", "your-azure-speech-key")
        self.speech_region = os.getenv("AZURE_SPEECH_REGION", "your-region")
        
        # Azure AI Inference configuration (GPT-4o)
        self.azure_ai_endpoint = os.getenv("AZURE_AI_ENDPOINT", "your-azure-ai-endpoint")
        self.azure_ai_api_key = os.getenv("AZURE_AI_API_KEY", "your-azure-ai-api-key")
        self.azure_ai_model = os.getenv("AZURE_AI_MODEL", "gpt-4o")
        
        # Initialize Azure AI Inference client
        self.ai_client = None
        if (self.azure_ai_api_key != "your-azure-ai-api-key" and 
            "your-azure-ai-endpoint" not in self.azure_ai_endpoint and
            self.azure_ai_api_key != "<API_KEY>"):
            try:
                self.ai_client = ChatCompletionsClient(
                    endpoint=self.azure_ai_endpoint,
                    credential=AzureKeyCredential(self.azure_ai_api_key),
                )
                print("✅ Azure AI Inference client initialized successfully")
            except Exception as e:
                print(f"⚠️ Failed to initialize Azure AI client: {e}")
        
        # Validate required environment variables
        self._validate_config()
        
        # Speech configuration
        self.speech_config = speechsdk.SpeechConfig(
            subscription=self.speech_key, 
            region=self.speech_region
        )
        
        # Translation configuration
        self.translation_config = speechsdk.translation.SpeechTranslationConfig(
            subscription=self.speech_key,
            region=self.speech_region
        )
        
        # Supported languages
        self.languages = {
            "English": "en-US",
            "Hindi": "hi-IN",
            "Spanish": "es-ES", 
            "French": "fr-FR",
            "German": "de-DE",
            "Italian": "it-IT",
            "Japanese": "ja-JP",
            "Chinese": "zh-CN",
            "Portuguese": "pt-BR",
            "Russian": "ru-RU",
            "Arabic": "ar-SA"
        }
        
        # Translation target languages
        self.target_languages = {
            "English": "en",
            "Hindi": "hi",
            "Spanish": "es",
            "French": "fr", 
            "German": "de",
            "Italian": "it",
            "Japanese": "ja",
            "Chinese": "zh",
            "Portuguese": "pt",
            "Russian": "ru",
            "Arabic": "ar"
        }
        
        self.is_listening = False
        self.recognition_results = queue.Queue()
    
    def _validate_config(self):
        """Validate that required environment variables are set"""
        missing_vars = []
        
        if self.speech_key == "your-azure-speech-key":
            missing_vars.append("AZURE_SPEECH_KEY")
        if self.speech_region == "your-region":
            missing_vars.append("AZURE_SPEECH_REGION")
        if self.azure_ai_api_key in ["your-azure-ai-api-key", "<API_KEY>"]:
            missing_vars.append("AZURE_AI_API_KEY")
        if "your-azure-ai-endpoint" in self.azure_ai_endpoint:
            missing_vars.append("AZURE_AI_ENDPOINT")
            
        if missing_vars:
            print(f"⚠️  Warning: Missing environment variables: {', '.join(missing_vars)}")
            print("💡 Create a .env file or set these environment variables for full functionality")
        else:
            print("✅ All required environment variables are configured")
        
        # Validate AI client initialization
        if self.ai_client:
            print("✅ Azure AI Inference client ready for GPT-4o translation")
        else:
            print("⚠️  Azure AI client not initialized - translation may not work")
        
    async def speech_to_text(self, audio_file: str, source_language: str) -> str:
        """Convert speech to text using Azure Speech Service"""
        try:
            # Validate credentials first
            if self.speech_key == "your-azure-speech-key" or self.speech_region == "your-region":
                return "❌ Please set your Azure Speech Service credentials in environment variables:\n- AZURE_SPEECH_KEY\n- AZURE_SPEECH_REGION"
            
            # Configure speech recognizer
            self.speech_config.speech_recognition_language = self.languages[source_language]
            audio_config = speechsdk.audio.AudioConfig(filename=audio_file)
            recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config, 
                audio_config=audio_config
            )
            
            # Perform recognition
            result = recognizer.recognize_once()
            
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                return result.text
            elif result.reason == speechsdk.ResultReason.NoMatch:
                return "No speech could be recognized. Please check:\n- Audio file contains clear speech\n- Correct source language selected\n- Audio file format is supported"
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation = result.cancellation_details
                error_details = f"Speech recognition was canceled.\nReason: {cancellation.reason}"
                if cancellation.reason == speechsdk.CancellationReason.Error:
                    error_details += f"\nError details: {cancellation.error_details}"
                    if "unauthorized" in cancellation.error_details.lower() or "403" in cancellation.error_details:
                        error_details += "\n\n🔑 This looks like an authentication issue. Please check:\n- Your AZURE_SPEECH_KEY is correct\n- Your AZURE_SPEECH_REGION is correct\n- Your Azure Speech Service resource is active"
                    elif "invalid" in cancellation.error_details.lower():
                        error_details += "\n\n📁 This might be an audio file issue. Please check:\n- File format is supported (WAV, MP3, etc.)\n- File is not corrupted\n- File contains audio data"
                return error_details
            else:
                return f"Recognition error: {result.reason}"
                
        except Exception as e:
            return f"Error in speech recognition: {str(e)}"
    
    async def translate_text(self, text: str, target_language: str, use_ai_foundry: bool = True) -> str:
        """Translate text using Azure AI Inference GPT-4o"""
        try:
            if self.ai_client:
                return await self._translate_with_azure_ai(text, target_language)
            else:
                return f"❌ Azure AI client not available. Please set AZURE_AI_API_KEY and AZURE_AI_ENDPOINT environment variables."
        except Exception as e:
            return f"Translation error: {str(e)}"

    async def _translate_with_azure_ai(self, text: str, target_language: str) -> str:
        """GPT-4o powered translation using Azure AI Inference client with enhanced Hindi support"""
        try:
            if not self.ai_client:
                return "❌ Azure AI client not available"
            
            # Enhanced system prompt for better Hindi translation
            if target_language.lower() == "hindi":
                system_content = """You are an expert English to Hindi translator. Translate the following text to natural, fluent Hindi. 
                Rules:
                - Use appropriate Devanagari script (हिंदी)
                - Maintain the original meaning and context
                - Use natural Hindi expressions, not literal word-for-word translation
                - For technical terms, use commonly accepted Hindi equivalents where available
                - Provide only the Hindi translation, no explanations or additional text"""
            else:
                system_content = f"You are an expert translator. Translate the following text to {target_language} with natural, fluent expression. Provide only the translation, no explanations."
            
            # Run the synchronous AI Inference call in a thread pool to make it async
            def make_translation_call():
                try:
                    response = self.ai_client.complete(
                        messages=[
                            SystemMessage(content=system_content),
                            UserMessage(content=text)
                        ],
                        max_tokens=400,
                        temperature=0.2,
                        top_p=0.9,
                        model=self.azure_ai_model
                    )
                    return response.choices[0].message.content.strip()
                except Exception as e:
                    raise e
            
            # Execute in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            with concurrent.futures.ThreadPoolExecutor() as executor:
                translation = await loop.run_in_executor(executor, make_translation_call)
            
            # Log for Hindi translations
            if target_language.lower() == "hindi":
                print(f"🇮🇳 GPT-4o Hindi Translation: {translation}")
            
            return translation
            
        except Exception as e:
            print(f"Azure AI translation error: {e}")
            return f"❌ GPT-4o translation error: {str(e)}"
    
    async def text_to_speech(self, text: str, target_language: str) -> Optional[str]:
        """Convert text to speech using Azure Speech Service"""
        try:
            # Skip TTS for error messages
            if text.startswith("❌") or "error" in text.lower() or "please set" in text.lower():
                print("Skipping TTS for error message")
                return None
            
            # Validate credentials
            if self.speech_key == "your-azure-speech-key" or self.speech_region == "your-region":
                print("TTS Error: Azure Speech credentials not set")
                return None
                
            # Configure speech synthesizer
            voice_map = {
                "en-US": "en-US-JennyNeural",
                "hi-IN": "hi-IN-SwaraNeural",
                "es-ES": "es-ES-ElviraNeural", 
                "fr-FR": "fr-FR-DeniseNeural",
                "de-DE": "de-DE-KatjaNeural",
                "it-IT": "it-IT-ElsaNeural",
                "ja-JP": "ja-JP-NanamiNeural",
                "zh-CN": "zh-CN-XiaoxiaoNeural",
                "pt-BR": "pt-BR-FranciscaNeural",
                "ru-RU": "ru-RU-SvetlanaNeural",
                "ar-SA": "ar-SA-ZariyahNeural"
            }
            
            target_code = self.languages.get(target_language, "en-US")
            voice_name = voice_map.get(target_code, "en-US-JennyNeural")
            
            # Create a new speech config for TTS to avoid conflicts
            tts_config = speechsdk.SpeechConfig(
                subscription=self.speech_key,
                region=self.speech_region
            )
            tts_config.speech_synthesis_voice_name = voice_name
            
            # Create output file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"output_speech_{timestamp}.wav"
            
            audio_config = speechsdk.audio.AudioOutputConfig(filename=output_file)
            synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=tts_config,
                audio_config=audio_config
            )
            
            print(f"Generating speech for: {text[:50]}...")
            
            # Synthesize speech synchronously but return the result
            def synthesize():
                return synthesizer.speak_text_async(text).get()
            
            # Run synthesis in thread to avoid blocking
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(synthesize)
                result = future.result(timeout=30)  # 30 second timeout
            
            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                print(f"Speech synthesis completed: {output_file}")
                return output_file
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation = result.cancellation_details
                print(f"TTS Canceled: {cancellation.reason} - {cancellation.error_details}")
                return None
            else:
                print(f"TTS failed: {result.reason}")
                return None
                
        except Exception as e:
            print(f"TTS Error: {str(e)}")
            return None
    
    def start_continuous_recognition(self, source_language: str, target_language: str):
        """Start continuous speech recognition with live translation"""
        try:
            # Validate credentials
            if self.speech_key == "your-azure-speech-key" or self.speech_region == "your-region":
                return "❌ Please set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables"
            
            if not self.ai_client:
                return "❌ Azure AI client not available. Please set AZURE_AI_API_KEY and AZURE_AI_ENDPOINT for live translation"
            
            # Stop any existing recognition
            if hasattr(self, 'current_recognizer'):
                self.current_recognizer.stop_continuous_recognition()
            
            # Clear previous results
            while not self.recognition_results.empty():
                try:
                    self.recognition_results.get_nowait()
                except queue.Empty:
                    break
            
            # Configure for continuous recognition with optimized settings
            self.speech_config.speech_recognition_language = self.languages[source_language]
            # Enable profanity filter and improve recognition quality
            self.speech_config.enable_dictation()
            self.speech_config.set_property(speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, "2000")
            
            # Use microphone input for live recognition
            audio_config = speechsdk.audio.AudioConfig(use_default_microphone=True)
            recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                audio_config=audio_config
            )
            
            # Set up event handlers
            def recognizing_handler(evt):
                # Handle partial results for real-time feedback
                if evt.result.text.strip():
                    partial_text = evt.result.text.strip()
                    print(f"Recognizing: {partial_text}")
                    # Store partial result for UI updates
                    self.recognition_results.put({
                        'timestamp': datetime.now().strftime("%H:%M:%S"),
                        'original': f"🎤 {partial_text}",
                        'translated': "⏳ Translating...",
                        'source_lang': source_language,
                        'target_lang': target_language,
                        'is_partial': True
                    })
            
            def recognized_handler(evt):
                if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech and evt.result.text.strip():
                    original_text = evt.result.text.strip()
                    print(f"✅ Final Recognition: {original_text}")
                    
                    # Translate using Azure OpenAI GPT-4o in a separate thread for speed
                    def translate_and_store():
                        try:
                            # Enhanced system prompt for better Hindi translation
                            if target_language.lower() == "hindi":
                                system_content = """You are an expert English to Hindi translator. Translate the following text to natural, fluent Hindi. 
                                Rules:
                                - Use appropriate Devanagari script (हिंदी)
                                - Maintain the original meaning and context
                                - Use natural Hindi expressions, not literal word-for-word translation
                                - For technical terms, use commonly accepted Hindi equivalents where available
                                - Provide only the Hindi translation, no explanations or additional text"""
                            else:
                                system_content = f"You are an expert translator. Translate the following text to {target_language} with natural, fluent expression. Provide only the translation, no explanations."
                            
                            # Use Azure AI Inference client for translation
                            response = self.ai_client.complete(
                                messages=[
                                    SystemMessage(content=system_content),
                                    UserMessage(content=original_text)
                                ],
                                max_tokens=300,
                                temperature=0.2,
                                top_p=0.9,
                                model=self.azure_ai_model
                            )
                            
                            translation = response.choices[0].message.content.strip()
                            print(f"✅ GPT-4o Translation: {translation}")
                            
                            # Store final result
                            self.recognition_results.put({
                                'timestamp': datetime.now().strftime("%H:%M:%S"),
                                'original': original_text,
                                'translated': translation,
                                'source_lang': source_language,
                                'target_lang': target_language,
                                'is_partial': False
                            })
                            
                        except Exception as e:
                            print(f"Live translation error: {e}")
                            self.recognition_results.put({
                                'timestamp': datetime.now().strftime("%H:%M:%S"),
                                'original': original_text,
                                'translated': f"❌ Translation error: {str(e)}",
                                'source_lang': source_language,
                                'target_lang': target_language,
                                'is_partial': False
                            })
                    
                    # Start translation in background thread
                    threading.Thread(target=translate_and_store, daemon=True).start()
            
            def canceled_handler(evt):
                print(f"Recognition canceled: {evt.result.cancellation_details}")
                if evt.result.cancellation_details.reason == speechsdk.CancellationReason.Error:
                    error_msg = f"❌ Recognition error: {evt.result.cancellation_details.error_details}"
                    self.recognition_results.put({
                        'timestamp': datetime.now().strftime("%H:%M:%S"),
                        'original': error_msg,
                        'translated': "Recognition stopped due to error",
                        'source_lang': source_language,
                        'target_lang': target_language,
                        'is_partial': False
                    })
            
            # Connect event handlers
            recognizer.recognizing.connect(recognizing_handler)
            recognizer.recognized.connect(recognized_handler)
            recognizer.canceled.connect(canceled_handler)
            
            # Start recognition
            recognizer.start_continuous_recognition()
            self.is_listening = True
            self.current_recognizer = recognizer
            
            return f"🎤 Started real-time listening for {source_language} → {target_language} translation..."
            
        except Exception as e:
            return f"❌ Error starting recognition: {str(e)}"
    
    def stop_continuous_recognition(self):
        """Stop continuous speech recognition"""
        try:
            if hasattr(self, 'current_recognizer') and self.current_recognizer:
                self.current_recognizer.stop_continuous_recognition()
                self.current_recognizer = None
            self.is_listening = False
            return "⏹️ Stopped listening."
        except Exception as e:
            return f"❌ Error stopping recognition: {str(e)}"

# Initialize the translator
translator = AzureSpeechTranslator()

# Async wrapper functions for Gradio
async def process_speech_file(audio_file, source_lang, target_lang, use_ai_foundry, generate_speech):
    """Process uploaded audio file"""
    if not audio_file:
        return "Please upload an audio file", "", "", None
    
    try:
        # Step 1: Speech to Text
        transcription = await translator.speech_to_text(audio_file, source_lang)
        
        # Step 2: Translation
        translation = await translator.translate_text(transcription, target_lang, use_ai_foundry)
        
        # Step 3: Text to Speech (optional) - Only if translation was successful
        audio_output = None
        if generate_speech and not translation.startswith("❌") and "error" not in translation.lower():
            print("Generating speech for translation...")
            audio_output = await translator.text_to_speech(translation, target_lang)
            if audio_output:
                print(f"Speech generated: {audio_output}")
            else:
                print("Speech generation failed or skipped")
        
        # Formatted results
        result_text = f"""
**Original Text ({source_lang}):**
{transcription}

**Translated Text ({target_lang}):**
{translation}

**Processing Time:** {datetime.now().strftime("%H:%M:%S")}
        """
        
        return result_text, transcription, translation, audio_output
        
    except Exception as e:
        return f"Processing error: {str(e)}", "", "", None

def start_live_translation(source_lang, target_lang):
    """Start continuous live translation"""
    result = translator.start_continuous_recognition(source_lang, target_lang)
    return result

def stop_live_translation():
    """Stop continuous live translation"""
    result = translator.stop_continuous_recognition()
    return result

def get_live_results():
    """Get live recognition results with enhanced real-time display"""
    results = []
    temp_results = []
    
    # Collect all available results
    while not translator.recognition_results.empty():
        try:
            result = translator.recognition_results.get_nowait()
            if result.get('is_partial', False):
                temp_results.append(result)
            else:
                results.append(result)
        except queue.Empty:
            break
    
    # Format results for display
    formatted_results = []
    
    # Show completed translations first (last 8 results)
    for result in results[-8:]:
        timestamp = result['timestamp']
        original = result['original']
        translated = result['translated']
        source_lang = result['source_lang']
        target_lang = result['target_lang']
        
        # Special formatting for Hindi translations
        if target_lang == "Hindi":
            formatted_results.append(
                f"🕐 [{timestamp}] 🗣️ {source_lang}: {original}\n"
                f"🇮🇳 → Hindi: {translated}\n"
                f"{'═' * 60}"
            )
        else:
            formatted_results.append(
                f"🕐 [{timestamp}] 🗣️ {source_lang}: {original}\n"
                f"🔄 → {target_lang}: {translated}\n"
                f"{'═' * 60}"
            )
    
    # Show most recent partial result if available
    if temp_results:
        latest_partial = temp_results[-1]
        formatted_results.append(
            f"\n⏳ LIVE: {latest_partial['original']}\n"
            f"🔄 {latest_partial['translated']}\n"
            f"{'┈' * 40}"
        )
    
    if formatted_results:
        return "\n".join(formatted_results)
    
    if translator.is_listening:
        return "🎤 🔴 LIVE: Listening for speech...\n\n🗣️ Speak clearly into your microphone\n🇮🇳 Real-time Hindi translations will appear here\n\n💡 Tip: Pause briefly between sentences for best results"
    else:
        return "⏹️ Not listening. Click 'Start Listening' to begin real-time translation to Hindi."

# Create Gradio Interface
def create_interface():
    """Create the Gradio interface"""
    
    with gr.Blocks(
        theme=gr.themes.Soft(),
        css="""
        .gradio-container {
            max-width: 1200px !important;
        }
        .header {
            text-align: center;
            background: linear-gradient(45deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        .feature-box {
            border: 1px solid #ddd;
            border-radius: 10px;
            padding: 15px;
            margin: 10px 0;
            background: #f9f9f9;
        }
        """,
        title="🎤 Azure Speech AI Translator"
    ) as demo:
        
        # Header
        gr.HTML("""
        <div class="header">
            <h1>🎤 Azure Speech AI Real-time Translator</h1>
            <p>Upload audio files or use live microphone for instant speech translation</p>
        </div>
        """)
        
        with gr.Tabs():
            # Tab 1: File Upload Translation
            with gr.TabItem("📁 File Translation"):
                gr.HTML('<div class="feature-box"><h3>Upload Audio for Translation</h3></div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        audio_input = gr.Audio(
                            label="Upload Audio File",
                            type="filepath"
                        )
                        
                        source_lang_file = gr.Dropdown(
                            choices=list(translator.languages.keys()),
                            value="English",
                            label="Source Language"
                        )
                        
                        target_lang_file = gr.Dropdown(
                            choices=list(translator.languages.keys()),
                            value="Hindi", 
                            label="Target Language"
                        )
                        
                        use_ai_foundry = gr.Checkbox(
                            label="Use AI Foundry for Translation (Required)",
                            value=True,
                            interactive=False
                        )
                        
                        generate_speech = gr.Checkbox(
                            label="Generate Speech Output",
                            value=True
                        )
                        
                        translate_btn = gr.Button(
                            "🚀 Translate Audio",
                            variant="primary",
                            size="lg"
                        )
                    
                    with gr.Column(scale=2):
                        result_output = gr.Markdown(
                            label="Translation Results",
                            value="Upload an audio file and click translate to see results here..."
                        )
                        
                        transcription_output = gr.Textbox(
                            label="Original Transcription",
                            lines=3
                        )
                        
                        translation_output = gr.Textbox(
                            label="Translation",
                            lines=3
                        )
                        
                        audio_output = gr.Audio(
                            label="Generated Speech",
                            type="filepath"
                        )
            
            # Tab 2: Real-time Hindi Translation
            with gr.TabItem("🇮🇳 Real-time Hindi Translation"):
                gr.HTML('<div class="feature-box"><h3>🎤 Real-time Speech → Hindi Translation with GPT-4o</h3></div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML("<h4>🎯 Real-time Settings</h4>")
                        
                        source_lang_live = gr.Dropdown(
                            choices=list(translator.languages.keys()),
                            value="English",
                            label="🗣️ Speak in Language",
                            info="Select the language you'll be speaking"
                        )
                        
                        target_lang_live = gr.Dropdown(
                            choices=list(translator.languages.keys()),
                            value="Hindi",
                            label="🇮🇳 Translate to Language",
                            info="Target language for translation"
                        )
                        
                        gr.HTML("<h5>🎤 Controls</h5>")
                        with gr.Row():
                            start_btn = gr.Button("🎤 Start Real-time Translation", variant="primary", size="lg")
                        with gr.Row():
                            stop_btn = gr.Button("⏹️ Stop Listening", variant="secondary")
                            refresh_btn = gr.Button("🔄 Refresh Results", variant="secondary")
                        
                        status_output = gr.Textbox(
                            label="🔴 Live Status",
                            value="Ready to start real-time translation...",
                            interactive=False,
                            lines=2
                        )
                        
                        gr.HTML("""
                        <div style="background: #f0f8ff; padding: 10px; border-radius: 5px; margin-top: 10px;">
                        <h5>💡 Real-time Tips:</h5>
                        <ul>
                        <li>🎯 Speak clearly and pause between sentences</li>
                        <li>🔄 Click "Refresh Results" to see new translations</li>
                        <li>🇮🇳 Optimized for natural Hindi translation</li>
                        <li>⚡ Powered by Azure Speech + GPT-4o</li>
                        </ul>
                        </div>
                        """)
                    
                    with gr.Column(scale=2):
                        gr.HTML("<h4>🇮🇳 Live Hindi Translations</h4>")
                        
                        live_results = gr.Textbox(
                            label="Real-time Translation Results",
                            lines=18,
                            value="Real-time Hindi translations will appear here...",
                            info="Live translations update automatically - click Refresh to see latest results"
                        )
            
            # Tab 3: General Live Translation  
            with gr.TabItem("🌐 Multi-language Live Translation"):
                gr.HTML('<div class="feature-box"><h3>Real-time Multi-language Translation</h3></div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML("<h4>🎯 Multi-language Settings</h4>")
                        
                        source_lang_multi = gr.Dropdown(
                            choices=list(translator.languages.keys()),
                            value="English",
                            label="Speak in Language"
                        )
                        
                        target_lang_multi = gr.Dropdown(
                            choices=list(translator.languages.keys()),
                            value="Spanish",
                            label="Translate to Language"  
                        )
                        
                        with gr.Row():
                            start_multi_btn = gr.Button("🎤 Start Listening", variant="primary")
                            stop_multi_btn = gr.Button("⏹️ Stop Listening", variant="secondary")
                            refresh_multi_btn = gr.Button("🔄 Refresh Results", variant="secondary")
                        
                        status_multi_output = gr.Textbox(
                            label="Status",
                            value="Ready to start...",
                            interactive=False
                        )
                    
                    with gr.Column(scale=2):
                        gr.HTML("<h4>📝 Live Translation Results</h4>")
                        
                        live_multi_results = gr.Textbox(
                            label="Live Translations",
                            lines=15,
                            value="Live translation results will appear here..."
                        )
            
            # Tab 4: Settings & Help
            with gr.TabItem("⚙️ Settings & Help"):
                gr.HTML('<div class="feature-box"><h3>Configuration & Help</h3></div>')
                
                gr.Markdown("""
                ## 🔧 Setup Instructions
                
                ### Azure Speech Service (Required)
                1. Create an Azure Speech Service resource in the Azure portal
                2. Set environment variables:
                   - `AZURE_SPEECH_KEY`: Your Azure Speech service key
                   - `AZURE_SPEECH_REGION`: Your Azure region (e.g., 'eastus')
                
                ### AI Foundry (Required for Translation)
                1. Set up your AI Foundry deployment
                2. Get your API endpoint and key
                3. Set environment variables:
                   - `AI_FOUNDRY_API_KEY`: Your AI Foundry API key
                   - `AI_FOUNDRY_ENDPOINT`: Your AI Foundry endpoint
                   - `AI_FOUNDRY_MODEL`: Your model deployment name
                
                ### Required Environment Variables:
                ```bash
                # Required for speech recognition
                AZURE_SPEECH_KEY=your-speech-service-key
                AZURE_SPEECH_REGION=your-region
                
                # Required for translation
                AI_FOUNDRY_API_KEY=your-ai-foundry-api-key
                AI_FOUNDRY_ENDPOINT=your-ai-foundry-endpoint
                AI_FOUNDRY_MODEL=your-model-name
                ```
                
                ## 🎯 Features
                
                - **Real-time Speech Recognition**: Convert speech to text using Azure Speech Service
                - **AI-Powered Translation**: High-quality translation using AI Foundry deployment
                - **Text-to-Speech**: Generate natural-sounding speech in target language
                - **Live Translation**: Continuous real-time translation
                - **Multi-language Support**: 10+ languages supported
                - **No Third-Party Translation APIs**: Uses only Azure Speech + AI Foundry services
                
                ## 🚀 Usage Tips
                
                1. **File Translation**: Upload clear audio files (WAV, MP3) for best results
                2. **Live Translation**: Ensure good microphone quality and minimal background noise
                3. **AI Foundry Translation**: Uses AI Foundry deployment for high-quality, contextual translations
                4. **Language Selection**: Choose the correct source language for better accuracy
                5. **Live Results**: Click "Refresh Results" button to update live translation display
                6. **Model Deployment**: Make sure to replace "gpt-4" in the code with your actual deployment name
                
                ## 📱 Supported Languages
                
                English, Spanish, French, German, Italian, Japanese, Chinese, Portuguese, Russian, Arabic
                
                ## 🐛 Troubleshooting
                
                ### Common Issues and Solutions:
                
                **Speech Recognition "ResultReason.Canceled":**
                - ✅ Verify Azure Speech Service credentials are set correctly
                - ✅ Check that your Azure subscription is active and has available quota
                - ✅ Ensure the audio file format is supported (WAV, MP3, M4A, FLAC)
                - ✅ Try with a different audio file to isolate the issue
                
                **No Generated Speech Output:**
                - ✅ Check console output for TTS error messages
                - ✅ Ensure translation was successful (no error messages)
                - ✅ Verify Azure Speech Service has TTS quota available
                - ✅ Check that the target language voice is supported
                
                **Live Translation Not Working:**
                - ✅ Grant microphone permissions to your browser/system
                - ✅ Check that your microphone is working in other applications
                - ✅ Ensure both Speech and OpenAI credentials are set
                - ✅ Click "Refresh Results" button to see new translations
                - ✅ Speak clearly with minimal background noise
                - ✅ Check console for error messages
                
                **OpenAI Library Version:**
                - Requires: `openai>=1.0.0`
                - Install/Update: `pip install --upgrade openai`
                - If issues persist: `pip uninstall openai && pip install openai`
                
                **Model Deployment Name:**
                - In your Azure OpenAI resource, note your GPT-4 deployment name
                - Set environment variable: `AZURE_OPENAI_DEPLOYMENT=your-deployment-name`
                - Default is "gpt-4" if not specified
                
                ## 🔧 Environment Variables Summary
                
                Create a `.env` file in your project directory with:
                ```
                AZURE_SPEECH_KEY=your-speech-service-key
                AZURE_SPEECH_REGION=your-region
                AZURE_OPENAI_KEY=your-openai-key
                AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
                AZURE_OPENAI_DEPLOYMENT=your-gpt4-deployment-name
                ```
                
                Replace with your actual deployment name
                - Example: If your deployment is called "my-gpt4", change to `model="my-gpt4"`
                
                **Environment Variables Setup:**
                ```bash
                # Windows (Command Prompt)
                set AZURE_SPEECH_KEY=your-actual-key-here
                set AZURE_SPEECH_REGION=your-region-here
                set AZURE_OPENAI_KEY=your-openai-key-here
                set AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
                
                # Windows (PowerShell)
                $env:AZURE_SPEECH_KEY="your-actual-key-here"
                $env:AZURE_SPEECH_REGION="your-region-here"
                $env:AZURE_OPENAI_KEY="your-openai-key-here"
                $env:AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com"
                
                # Linux/Mac
                export AZURE_SPEECH_KEY="your-actual-key-here"
                export AZURE_SPEECH_REGION="your-region-here"
                export AZURE_OPENAI_KEY="your-openai-key-here"
                export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com"
                ```
                
                **Audio File Requirements:**
                - Clear speech with minimal background noise
                - Supported formats: WAV (recommended), MP3, M4A, FLAC
                - Sample rate: 16kHz or higher recommended
                - File size: Under 10MB for best performance
                
                **Azure Setup Checklist:**
                1. Create Speech Service resource in Azure Portal
                2. Create Azure OpenAI resource in Azure Portal
                3. Deploy a GPT-4 model in your OpenAI resource (remember the deployment name)
                4. Copy keys and endpoints from both resources
                5. Set all required environment variables before running the app
                6. Update the model name in the code to match your GPT-4 deployment name
                7. Restart your terminal/command prompt after setting variables
                8. Ensure your Azure subscription has available quota for both services
                
                - Make sure Azure credentials are properly set
                - Check microphone permissions for live translation
                - For live translation, click "Refresh Results" to see new translations
                - Audio files should be in common formats (WAV, MP3, M4A)
                """)
        
        # Event handlers
        translate_btn.click(
            fn=process_speech_file,
            inputs=[audio_input, source_lang_file, target_lang_file, use_ai_foundry, generate_speech],
            outputs=[result_output, transcription_output, translation_output, audio_output]
        )
        
        # Hindi translation tab handlers
        start_btn.click(
            fn=start_live_translation,
            inputs=[source_lang_live, target_lang_live],
            outputs=[status_output]
        )
        
        stop_btn.click(
            fn=stop_live_translation,
            outputs=[status_output]
        )
        
        refresh_btn.click(
            fn=get_live_results,
            outputs=[live_results]
        )
        
        # Multi-language translation tab handlers
        start_multi_btn.click(
            fn=start_live_translation,
            inputs=[source_lang_multi, target_lang_multi],
            outputs=[status_multi_output]
        )
        
        stop_multi_btn.click(
            fn=stop_live_translation,
            outputs=[status_multi_output]
        )
        
        refresh_multi_btn.click(
            fn=get_live_results,
            outputs=[live_multi_results]
        )
    
    return demo

def test_configuration():
    """Test if the configuration is working"""
    print("\n🔧 Testing Configuration...")
    
    # Test environment variables
    required_vars = ["AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION", "AZURE_AI_API_KEY", "AZURE_AI_ENDPOINT"]
    all_set = True
    
    for var in required_vars:
        value = os.getenv(var)
        if not value or value.startswith("your-") or value == "<API_KEY>":
            print(f"❌ {var}: Not set or using placeholder")
            all_set = False
        else:
            print(f"✅ {var}: Configured")
    
    model = os.getenv("AZURE_AI_MODEL", "gpt-4o")
    print(f"ℹ️  AZURE_AI_MODEL: {model}")
    
    if all_set:
        print("🎉 Configuration looks good! Ready for real-time speech → Hindi translation!")
    else:
        print("⚠️  Please check your .env file or environment variables.")
    
    return all_set

if __name__ == "__main__":
    print("🎤 Azure Speech AI Translator")
    print("=" * 50)
    
    # Test configuration first
    config_ok = test_configuration()
    
    # Create and launch the interface
    demo = create_interface()
    
    print("\n🚀 Starting web interface...")
    print("📝 Access the app at: http://localhost:7860")
    if not config_ok:
        print("⚠️  Some features may not work without proper configuration")
    print("💡 For live translation, use the 'Refresh Results' button to see new translations")
    
    # Launch with custom configuration
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True to create public link
        debug=True,
        show_error=True
    )