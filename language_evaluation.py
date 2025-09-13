import os
import wave
import string
import json
import numpy as np
from vosk import Model, KaldiRecognizer
from collections import defaultdict
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

class LanguageEvaluationModel:
    def __init__(self, model_path=None):
        # Set default model path if not provided
        if model_path is None:
            model_path = r"C:\Users\Lenovo\Downloads\Audio vosk\vosk-model-small-en-us-0.15"
        
        # Check if model path exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Vosk model path {model_path} does not exist.")
        
        # Load Vosk model
        self.model = Model(model_path)
        self.common_errors = {
            'their': ['there', "they're"],
            'there': ['their', "they're"],
            "they're": ['their', 'there'],
            'your': ["you're"],
            "you're": ['your'],
            'its': ["it's"],
            "it's": ['its']
        }
        print(f"Language Evaluation Model initialized with Vosk model: {model_path}")
    
    def remove_punctuation(self, text):
        return text.translate(str.maketrans('', '', string.punctuation)).lower()
    
    def calculate_correct_word_percentage(self, expected_sentence, transcribed_sentence):
        expected_words = self.remove_punctuation(expected_sentence).split()
        transcribed_words = self.remove_punctuation(transcribed_sentence).split()
        correct_words = sum(1 for word in expected_words if word in transcribed_words)
        word_match_percentage = (correct_words / max(1, len(expected_words))) * 100
        return correct_words, word_match_percentage
    
    def transcribe_audio(self, audio_path):
        """Transcribe audio using Vosk speech recognition"""
        try:
            # Check if file exists
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file {audio_path} does not exist.")
            
            # Initialize recognizer
            wf = wave.open(audio_path, "rb")
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
                raise ValueError("Audio file must be WAV format mono PCM.")
            
            recognizer = KaldiRecognizer(self.model, wf.getframerate())
            recognizer.SetWords(True)
            
            result_text = ""
            words_info = []
            
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if recognizer.AcceptWaveform(data):
                    res = json.loads(recognizer.Result())
                    result_text += res.get("text", "") + " "
                    words_info += res.get("result", [])
            
            final_res = json.loads(recognizer.FinalResult())
            result_text += final_res.get("text", "")
            words_info += final_res.get("result", [])
            
            wf.close()
            
            return result_text.strip(), words_info
            
        except Exception as e:
            print(f"Error in transcription: {e}")
            return "", []
    
    def evaluate_language(self, audio_path, expected_sentence=None):
        """Evaluate language quality and grammar"""
        try:
            # Transcribe audio to text
            transcription, words_info = self.transcribe_audio(audio_path)
            
            if not transcription:
                return {
                    'transcription': '',
                    'grammar_score': 0,
                    'vocabulary_richness': 0,
                    'confidence': 0,
                    'error': 'No transcription generated'
                }
            
            # Calculate confidence from Vosk
            confidence = sum(w["conf"] for w in words_info) / len(words_info) if words_info else 0.0
            
            # If expected sentence is provided, calculate word match
            word_match_info = {}
            if expected_sentence:
                correct_words, word_match_percentage = self.calculate_correct_word_percentage(
                    expected_sentence, transcription
                )
                word_match_info = {
                    'expected_sentence': expected_sentence,
                    'correct_words': correct_words,
                    'total_expected_words': len(expected_sentence.split()),
                    'word_match_percentage': round(word_match_percentage, 2),
                    'perfect_match': correct_words == len(expected_sentence.split())
                }
            
            # Analyze language quality
            analysis = self._analyze_text(transcription)
            
            # Combine all results
            result = {
                'transcription': transcription,
                'grammar_score': analysis['grammar_score'],
                'vocabulary_richness': analysis['vocabulary_richness'],
                'common_errors': analysis['common_errors'],
                'sentence_structure': analysis['sentence_structure'],
                'confidence': round(confidence, 2),
                'word_count': len(transcription.split()),
                **word_match_info
            }
            
            return result
            
        except Exception as e:
            print(f"Error in language evaluation: {e}")
            return {
                'transcription': '',
                'grammar_score': 0,
                'error': str(e)
            }
    
    def _analyze_text(self, text):
        """Analyze text for language quality"""
        if not text:
            return {
                'grammar_score': 0,
                'vocabulary_richness': 0,
                'common_errors': [],
                'sentence_structure': 0
            }
        
        # Tokenize and POS tag
        tokens = word_tokenize(text.lower())
        pos_tags = pos_tag(tokens)
        
        # Calculate basic metrics
        word_count = len(tokens)
        unique_words = len(set(tokens))
        vocabulary_richness = unique_words / word_count if word_count > 0 else 0
        
        # Check for common errors
        common_errors = self._find_common_errors(tokens)
        
        # Analyze sentence structure
        sentence_score = self._analyze_sentence_structure(text)
        
        # Overall grammar score (simplified)
        error_penalty = min(0.3, len(common_errors) * 0.1)  # Max 30% penalty for errors
        grammar_score = max(0, min(1, 
            0.6 * sentence_score +
            0.4 * vocabulary_richness -
            error_penalty
        ))
        
        return {
            'grammar_score': grammar_score,
            'vocabulary_richness': vocabulary_richness,
            'common_errors': common_errors,
            'sentence_structure': sentence_score
        }
    
    def _find_common_errors(self, tokens):
        """Find common grammatical errors"""
        errors = []
        for i, word in enumerate(tokens):
            if word in self.common_errors:
                # Check context for potential errors
                errors.append({
                    'word': word,
                    'suggestions': self.common_errors[word],
                    'position': i
                })
        return errors
    
    def _analyze_sentence_structure(self, text):
        """Analyze sentence structure quality"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.5
        
        # Calculate average sentence length (normalized)
        avg_length = np.mean([len(s.split()) for s in sentences])
        length_score = min(1, avg_length / 15)  # Normalize to 0-1
        
        # Check for variety in sentence starters
        starters = [s.split()[0].lower() for s in sentences if s.split()]
        starter_variety = len(set(starters)) / len(starters) if starters else 0.5
        
        return 0.6 * length_score + 0.4 * starter_variety