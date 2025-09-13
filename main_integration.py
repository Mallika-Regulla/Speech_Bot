import argparse
import json
import tkinter as tk
from tkinter import messagebox, Label, Frame, Button, Text, Scrollbar
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from datetime import datetime
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
from PIL import Image, ImageTk
import csv
import os
import random
import re
import time
import threading

from voice_intonation import VoiceIntonationModel
from stuttering_detection import StutteringDetectionModel
from language_evaluation import LanguageEvaluationModel

class SpeechBot:
    def __init__(self):
        # Initialize models
        print("Initializing Speech Bot Models...")
        self.intonation_model = VoiceIntonationModel()
        
        # Initialize stuttering model with Whisper
        try:
            self.stuttering_model = StutteringDetectionModel(model_size="base")
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            self.stuttering_model = None
        
        # Initialize language model with Vosk
        try:
            self.language_model = LanguageEvaluationModel()
        except FileNotFoundError as e:
            print(f"Vosk model not found: {e}")
            self.language_model = None
        
        print("All models loaded successfully!")
        
        # Load questions from files
        self.intonation_questions = self.load_questions_from_file("intonation.txt")
        self.mild_questions = self.load_questions_from_file("mild.txt")
        self.moderate_questions = self.load_questions_from_file("moderate.txt")
        self.severe_questions = self.load_questions_from_file("severe.txt")
        self.stuttering_questions = self.load_questions_from_file("stuttering.txt")
        
        # User state
        self.user_name = None
        self.current_mode = "language"  # language, stuttering, intonation
        self.current_difficulty = "mild"  # mild, moderate, severe
        self.is_active = False
        self.wake_word = "hello speech bot"
        
        # Audio recording
        self.sample_rate = 44100
        self.recording_duration = 4
        self.last_audio_file = None
        
        # Performance tracking
        self.performance_history = []
        
        # Start wake word detection in a separate thread
        self.wake_word_thread = threading.Thread(target=self.detect_wake_word)
        self.wake_word_thread.daemon = True
        self.wake_word_thread.start()
    
    def load_questions_from_file(self, filename):
        """Load questions from a text file"""
        questions = []
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                for line in file:
                    line = line.strip()
                    if line and not line.startswith('#') and not line.startswith('//'):
                        questions.append(line)
            print(f"Loaded {len(questions)} questions from {filename}")
        except FileNotFoundError:
            print(f"Question file {filename} not found. Using default questions.")
            questions = ["Please say something clearly."]
        except Exception as e:
            print(f"Error loading questions from {filename}: {e}")
            questions = ["Please say something clearly."]
        
        return questions
    
    def get_random_question(self, mode=None, difficulty=None):
        """Get a random question based on current mode and difficulty"""
        if mode is None:
            mode = self.current_mode
        if difficulty is None:
            difficulty = self.current_difficulty
        
        if mode == "language":
            if difficulty == "mild" and self.mild_questions:
                return random.choice(self.mild_questions)
            elif difficulty == "moderate" and self.moderate_questions:
                return random.choice(self.moderate_questions)
            elif difficulty == "severe" and self.severe_questions:
                return random.choice(self.severe_questions)
            else:
                return "Please repeat after me."
        
        elif mode == "stuttering" and self.stuttering_questions:
            return random.choice(self.stuttering_questions)
        
        elif mode == "intonation" and self.intonation_questions:
            return random.choice(self.intonation_questions)
        
        return "Please say something clearly."
    
    def record_audio(self, duration=4):
        """Record audio from microphone"""
        try:
            recording = sd.rec(int(duration * self.sample_rate), 
                              samplerate=self.sample_rate, 
                              channels=1, 
                              dtype='float32')
            sd.wait()
            audio_file = 'recorded_audio.wav'
            write(audio_file, self.sample_rate, (recording * 32767).astype(np.int16))
            self.last_audio_file = audio_file
            return audio_file
        except Exception as e:
            print(f"Recording error: {e}")
            return None
    
    def transcribe_audio(self, audio_path):
        """Transcribe audio using available models"""
        try:
            if self.language_model:
                transcription, _ = self.language_model.transcribe_audio(audio_path)
                return transcription
            return ""
        except:
            return ""
    
    def detect_wake_word(self):
        """Continuously listen for the wake word"""
        while True:
            if not self.is_active:
                # Record a short audio snippet
                audio_file = self.record_audio(2)
                if audio_file:
                    transcription = self.transcribe_audio(audio_file)
                    if transcription and self.wake_word in transcription.lower():
                        print(f"Wake word detected: {transcription}")
                        self.activate_bot()
                time.sleep(1)  # Check every second
    
    def activate_bot(self):
        """Activate the speech bot"""
        self.is_active = True
        print("Speech Bot activated!")
        
        # Ask for user's name if not already known
        if not self.user_name:
            self.speak("Hello! I'm your Speech Bot. What's your name?")
            audio_file = self.record_audio(3)
            name = self.transcribe_audio(audio_file)
            if name:
                self.user_name = name.split()[-1]  # Get the last word as name
                self.speak(f"Nice to meet you, {self.user_name}! Let's begin with language exercises.")
            else:
                self.speak("I didn't catch your name. Let's call you Friend for now.")
                self.user_name = "Friend"
        
        # Start with language exercises
        self.start_exercise_session()
    
    def deactivate_bot(self):
        """Deactivate the speech bot"""
        self.is_active = False
        self.speak(f"Goodbye, {self.user_name}! Have a great day!")
        print("Speech Bot deactivated.")
    
    def speak(self, text):
        """Simulate speaking (in real implementation, use TTS)"""
        print(f"BOT: {text}")
        # In Raspberry Pi, you would use a TTS engine here
        # os.system(f"espeak '{text}'")  # Example with espeak
    
    def process_command(self, command):
        """Process voice commands"""
        command = command.lower()
        
        if "switch to stuttering" in command or "stuttering model" in command:
            self.current_mode = "stuttering"
            self.speak("Switching to stuttering exercises.")
            return True
        
        elif "switch to intonation" in command or "intonation model" in command:
            self.current_mode = "intonation"
            self.speak("Switching to intonation exercises.")
            return True
        
        elif "switch to language" in command or "language model" in command:
            self.current_mode = "language"
            self.speak("Switching to language exercises.")
            return True
        
        elif "set difficulty to mild" in command:
            self.current_difficulty = "mild"
            self.speak("Setting difficulty to mild.")
            return True
        
        elif "set difficulty to moderate" in command:
            self.current_difficulty = "moderate"
            self.speak("Setting difficulty to moderate.")
            return True
        
        elif "set difficulty to severe" in command:
            self.current_difficulty = "severe"
            self.speak("Setting difficulty to severe.")
            return True
        
        elif "bye" in command or "goodbye" in command or "exit" in command:
            self.deactivate_bot()
            return True
        
        return False
    
    def start_exercise_session(self):
        """Start an exercise session"""
        while self.is_active:
            # Get a question based on current mode and difficulty
            question = self.get_random_question()
            self.speak(question)
            
            # Record user's response
            audio_file = self.record_audio(self.recording_duration)
            
            if audio_file:
                # Check if this is a command
                transcription = self.transcribe_audio(audio_file)
                if transcription and self.process_command(transcription):
                    continue  # Command processed, continue to next iteration
                
                # Process the response with the appropriate model
                results = self.process_audio(audio_file, question)
                
                # Provide feedback
                self.provide_feedback(results)
                
                # Store performance
                self.performance_history.append({
                    'timestamp': datetime.now(),
                    'mode': self.current_mode,
                    'difficulty': self.current_difficulty,
                    'question': question,
                    'results': results
                })
    
    def process_audio(self, audio_path, expected_text=None):
        """Process audio through the appropriate model"""
        results = {
            'timestamp': datetime.now().isoformat(),
            'audio_file': audio_path,
            'mode': self.current_mode,
            'analysis': None,
            'score': 0
        }
        
        try:
            if self.current_mode == "language" and self.language_model:
                results['analysis'] = self.language_model.evaluate_language(audio_path, expected_text)
                results['score'] = results['analysis'].get('grammar_score', 0.5) * 100
            
            elif self.current_mode == "stuttering" and self.stuttering_model:
                results['analysis'] = self.stuttering_model.detect_stuttering(audio_path)
                # Invert stuttering percentage for score (less stuttering = higher score)
                stutter_percentage = results['analysis'].get('stutter_percentage', 0)
                results['score'] = max(0, 100 - stutter_percentage * 2)  # Scale appropriately
            
            elif self.current_mode == "intonation" and self.intonation_model:
                # For intonation, we need to extract the expected intonation type from the question
                expected_intonation = None
                if expected_text:
                    if expected_text.endswith('?'):
                        expected_intonation = "question"
                    elif expected_text.endswith('!'):
                        expected_intonation = "exclamation"
                    else:
                        expected_intonation = "statement"
                
                results['analysis'] = self.intonation_model.predict_intonation(audio_path, expected_intonation)
                # Score based on whether intonation matched expectation
                if results['analysis']['intonation'] == expected_intonation:
                    results['score'] = 100 * results['analysis'].get('confidence', 0.7)
                else:
                    results['score'] = 30  # Low score for incorrect intonation
            
            return results
            
        except Exception as e:
            print(f"Error processing audio: {e}")
            results['error'] = str(e)
            return results
    
    def provide_feedback(self, results):
        """Provide feedback based on analysis results"""
        if not results or 'analysis' not in results:
            self.speak("I couldn't analyze your speech. Please try again.")
            return
        
        analysis = results['analysis']
        score = results['score']
        
        if self.current_mode == "language":
            if 'word_match_percentage' in analysis:
                match_percentage = analysis['word_match_percentage']
                if match_percentage > 80:
                    self.speak("Excellent pronunciation! You matched most of the words correctly.")
                elif match_percentage > 60:
                    self.speak("Good job! You matched many words correctly.")
                else:
                    self.speak("Try to enunciate more clearly. Let's practice that again.")
            
            if analysis.get('grammar_score', 0) > 0.7:
                self.speak("Your sentence structure was good.")
            else:
                self.speak("Work on your sentence structure. Try to form complete sentences.")
        
        elif self.current_mode == "stuttering":
            if analysis.get('has_stuttering', False):
                severity = "severely" if analysis.get('is_severe', False) else "somewhat"
                self.speak(f"I detected {severity} disfluent speech. Try to speak more slowly and deliberately.")
            else:
                self.speak("Good fluency! Your speech was smooth and clear.")
        
        elif self.current_mode == "intonation":
            expected_intonation = "statement"  # Default
            if results.get('question', '').endswith('?'):
                expected_intonation = "question"
            elif results.get('question', '').endswith('!'):
                expected_intonation = "exclamation"
            
            if analysis.get('intonation', '') == expected_intonation:
                self.speak("Good intonation! You expressed the right emotion.")
            else:
                self.speak(f"Try to sound more like a {expected_intonation}. {analysis.get('feedback', '')}")
        
        # General feedback based on score
        if score > 80:
            self.speak("Excellent work! Let's try another one.")
        elif score > 60:
            self.speak("Good job! Keep practicing.")
        else:
            self.speak("Let's try that again. You can do it!")
    
    def save_performance_report(self):
        """Save performance report to CSV file"""
        filename = f"speech_bot_performance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        with open(filename, 'w', newline='') as csvfile:
            fieldnames = ['timestamp', 'mode', 'difficulty', 'question', 'score']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for entry in self.performance_history:
                writer.writerow({
                    'timestamp': entry['timestamp'],
                    'mode': entry['mode'],
                    'difficulty': entry['difficulty'],
                    'question': entry['question'],
                    'score': entry['results'].get('score', 0)
                })
        
        print(f"Performance report saved to {filename}")
        return filename

# For command-line usage
def main():
    bot = SpeechBot()
    
    print("Speech Bot initialized. Say 'hello speech bot' to activate.")
    print("Available commands:")
    print("- Switch to [language/stuttering/intonation] model")
    print("- Set difficulty to [mild/moderate/severe]")
    print("- Say 'bye' to exit")
    
    # Keep the program running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nSaving performance report...")
        bot.save_performance_report()
        print("Goodbye!")

if __name__ == "__main__":
    main()