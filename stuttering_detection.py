import numpy as np
import torch
import torch.nn as nn
from collections import deque
import whisper
import tempfile
import wave
import os
import librosa

class StutteringDetectionModel:
    def __init__(self, model_size="base"):
        """Initialize the stuttering detection model with Whisper"""
        print("Loading Whisper model for stuttering detection...")
        try:
            self.model = whisper.load_model(model_size)
            print("Whisper model loaded successfully!")
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            self.model = None
        
        self.buffer = deque(maxlen=10)  # Buffer for real-time analysis
        self.audio_buffer = deque(maxlen=16000 * 10)  # 10 seconds buffer at 16kHz
    
    def transcribe_audio(self, audio_path):
        """Transcribe audio using Whisper speech recognition"""
        if self.model is None:
            return "", []
        
        try:
            result = self.model.transcribe(audio_path, language="en")
            return result["text"].strip(), result.get("segments", [])
        except Exception as e:
            print(f"Error transcribing audio: {e}")
            return "", []
    
    def process_text(self, text):
        """Process and analyze the recognized text for stuttering patterns."""
        if not text.strip():
            return "", 0

        words = text.split()
        processed_words = []
        dash_count = 0

        for i, word in enumerate(words):
            # Clean the word (remove punctuation for comparison)
            clean_word = ''.join(c.lower() for c in word if c.isalnum())

            # Heuristic 1: Check for repetition (e.g., "I I I am" -> "I -- am")
            if i > 0:
                prev_clean = ''.join(c.lower() for c in words[i-1] if c.isalnum())
                if clean_word == prev_clean and clean_word:
                    processed_words.append("--")
                    dash_count += 1
                    continue

            # Heuristic 2: Check for very short utterances or filler words
            if len(clean_word) <= 2 and clean_word in ['um', 'uh', 'er', 'ah', 'eh', 'mm', 'hm']:
                processed_words.append("--")
                dash_count += 1
            else:
                processed_words.append(word)

        return " ".join(processed_words), dash_count
    
    def extract_stuttering_features(self, audio_path):
        """Extract features for stuttering detection using audio analysis"""
        try:
            y, sr = librosa.load(audio_path, sr=16000)
            
            # Extract relevant features for stuttering
            features = []
            
            # Silence ratio
            energy = librosa.feature.rms(y=y)
            silence_ratio = np.mean(energy < 0.01)
            features.append(silence_ratio)
            
            # Repetition features (simplified)
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
            features.append(tempo / 200)  # Normalized
            
            # Add more stuttering-specific features
            zero_crossing = np.mean(librosa.feature.zero_crossing_rate(y=y))
            features.append(zero_crossing)
            
            # Spectral features
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
            features.append(spectral_centroid / 1000)  # Normalize
            
            # Pad or truncate to fixed size
            while len(features) < 100:
                features.append(0)
            features = features[:100]
            
            return np.array(features).reshape(1, 1, -1)
            
        except Exception as e:
            print(f"Error extracting stuttering features: {e}")
            return np.zeros((1, 1, 100))
    
    def detect_stuttering(self, audio_path):
        """Detect stuttering in audio using both Whisper and audio features"""
        try:
            # Transcribe audio using Whisper
            text, segments = self.transcribe_audio(audio_path)
            
            if not text:
                return {
                    'has_stuttering': False,
                    'confidence': 0.0,
                    'is_severe': False,
                    'error': 'No speech detected'
                }
            
            # Process text for stuttering patterns
            processed_text, dash_count = self.process_text(text)
            total_words = len(text.split())
            
            # Calculate stuttering percentage
            if total_words > 0:
                stutter_percentage = (dash_count / total_words) * 100
            else:
                stutter_percentage = 0
            
            # Determine stuttering severity
            has_stuttering = stutter_percentage > 5  # More than 5% stuttering words
            is_severe = stutter_percentage > 15  # More than 15% stuttering words
            
            # Extract audio features for additional analysis
            audio_features = self.extract_stuttering_features(audio_path)
            
            # Combine text-based and audio-based confidence
            text_confidence = min(1.0, stutter_percentage / 30)  # Normalize to 0-1
            audio_confidence = 0.3  # Placeholder for audio-based analysis
            
            # Final confidence score
            confidence = 0.7 * text_confidence + 0.3 * audio_confidence
            
            return {
                'has_stuttering': has_stuttering,
                'confidence': confidence,
                'is_severe': is_severe,
                'stutter_percentage': stutter_percentage,
                'dash_count': dash_count,
                'total_words': total_words,
                'processed_text': processed_text,
                'original_text': text
            }
            
        except Exception as e:
            print(f"Error in stuttering detection: {e}")
            return {
                'has_stuttering': False, 
                'confidence': 0.0, 
                'error': str(e)
            }