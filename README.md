# 🎤 Azure Speech AI Translator

A real-time speech translation application using Azure Speech Service and Azure OpenAI.

## ✨ Features

- **Real-time Speech Recognition**: Convert speech to text using Azure Speech Service
- **AI-Powered Translation**: High-quality translation using Azure OpenAI GPT-4
- **Text-to-Speech**: Generate natural-sounding speech in target language
- **Live Translation**: Continuous real-time translation from microphone
- **Multi-language Support**: 10+ languages supported
- **Web Interface**: Easy-to-use Gradio web interface

## 🚀 Quick Start

### 1. Setup
```bash
# Install dependencies
python setup.py

# Or manually:
pip install -r requirements.txt
```

### 2. Configure Azure Services

Create a `.env` file with your Azure credentials:

```env
# Azure Speech Service
AZURE_SPEECH_KEY=your-azure-speech-key
AZURE_SPEECH_REGION=your-region

# Azure OpenAI
AZURE_OPENAI_KEY=your-openai-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your-gpt4-deployment-name
```

### 3. Run the Application
```bash
python app.py
```

Access the web interface at: http://localhost:7860

## 🔧 Azure Setup

### Azure Speech Service
1. Create an Azure Speech Service resource in the Azure portal
2. Copy the key and region to your `.env` file

### Azure OpenAI
1. Create an Azure OpenAI resource in the Azure portal
2. Deploy a GPT-4 model (note the deployment name)
3. Copy the key, endpoint, and deployment name to your `.env` file

## 📱 Supported Languages

- English (en-US)
- Spanish (es-ES)
- French (fr-FR)
- German (de-DE)
- Italian (it-IT)
- Japanese (ja-JP)
- Chinese (zh-CN)
- Portuguese (pt-BR)
- Russian (ru-RU)
- Arabic (ar-SA)

## 🎯 Usage

### File Translation
1. Upload an audio file (WAV, MP3, etc.)
2. Select source and target languages
3. Click "Translate Audio"
4. View transcription, translation, and generated speech

### Live Translation
1. Select source and target languages
2. Click "Start Listening"
3. Speak into your microphone
4. Click "Refresh Results" to see translations
5. Click "Stop Listening" when done

## 🐛 Troubleshooting

### Common Issues

**"Please set your Azure credentials"**
- Check your `.env` file has correct values
- Ensure no placeholder values remain

**Speech recognition fails**
- Verify Azure Speech Service credentials
- Check audio file format is supported
- Ensure clear audio quality

**Translation errors**
- Verify Azure OpenAI credentials
- Check deployment name is correct
- Ensure sufficient quota

**Live translation not working**
- Grant microphone permissions
- Click "Refresh Results" button
- Check console for error messages

## 📋 Requirements

- Python 3.8+
- Azure Speech Service subscription
- Azure OpenAI subscription
- Microphone (for live translation)

## 🔒 Security

- Keep your Azure credentials secure
- Don't commit `.env` file to version control
- Use environment variables in production

## 📄 License

This project is for educational and demonstration purposes.