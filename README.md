# Speech Therapy Bot

A comprehensive speech therapy assistant that integrates three specialized models for language evaluation, stuttering detection, and voice intonation analysis. Designed for deployment on Raspberry Pi with wake word activation.

## Features

- **Wake Word Activation**: Activated by saying "hello speech bot"
- **Multi-Model Integration**: 
  - Language Evaluation (Vosk-based)
  - Stuttering Detection (Whisper-based)
  - Voice Intonation Analysis
- **Adaptive Difficulty Levels**: Mild, moderate, and severe exercises
- **Voice Command Control**: Switch between models using voice commands
- **Performance Tracking**: CSV logging of all sessions
- **Raspberry Pi Optimized**: Designed for embedded deployment

## Model Files

The system uses text files for exercise questions:

- `intonation.txt` - Questions for voice intonation practice
- `mild.txt` - Easy language exercises
- `moderate.txt` - Intermediate language exercises  
- `severe.txt` - Advanced language exercises
- `stuttering.txt` - Exercises for stuttering practice

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd speech_bot