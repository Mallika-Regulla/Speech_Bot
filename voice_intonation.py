import numpy as np
import librosa
import torch
import torch.nn as nn
from scipy.ndimage import median_filter

class VoiceIntonationModel:
    def __init__(self):
        self.model = self._build_model()
        self._dummy_training()
    
    def _build_model(self):
        """Simple neural network for intonation analysis"""
        model = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)  # 3 classes: statement, question, exclamation
        )
        return model
    
    def _dummy_training(self):
        """Dummy training for demonstration"""
        print("Voice Intonation Model initialized (dummy weights)")
    
    def extract_pitch(self, y, sr, fmin=85.0, fmax=600.0):
        """Extract pitch using YIN algorithm"""
        pitches = librosa.yin(y, fmin=fmin, fmax=fmax, sr=sr)
        return np.nan_to_num(pitches)
    
    def smooth_pitch(self, pitch_values, window_size=15):
        """Smooth pitch values using median filter"""
        return median_filter(pitch_values, size=window_size)
    
    def extract_features(self, audio_path):
        """Extract audio features for intonation analysis"""
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=44100)
            
            # Extract pitch features
            pitch_values = self.extract_pitch(y, sr)
            smoothed_pitch = self.smooth_pitch(pitch_values)
            
            # Filter out extreme values
            filtered_pitch = [p for p in smoothed_pitch if 50 < p < 500]
            
            if len(filtered_pitch) < 50:
                return np.zeros((1, 10)), filtered_pitch, None
            
            # Calculate features
            seg_len = min(100, len(filtered_pitch))
            start_avg = np.mean(filtered_pitch[:seg_len])
            end_avg = np.mean(filtered_pitch[-seg_len:])
            median_pitch = np.median(filtered_pitch)
            ratio = (end_avg - start_avg) / start_avg if start_avg > 0 else 0
            
            # Additional features
            pitch_std = np.std(filtered_pitch)
            pitch_range = np.max(filtered_pitch) - np.min(filtered_pitch)
            
            # MFCC features
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_means = np.mean(mfccs, axis=1)[:5]  # First 5 MFCC means
            
            # Combine all features
            features = np.array([
                start_avg, end_avg, median_pitch, ratio, 
                pitch_std, pitch_range, *mfcc_means
            ])
            
            # Pad or truncate to 10 features
            if len(features) < 10:
                features = np.pad(features, (0, 10 - len(features)))
            else:
                features = features[:10]
                
            return features.reshape(1, -1), filtered_pitch, median_pitch
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return np.zeros((1, 10)), [], None
    
    def classify_intonation(self, pitch_values, expected_intonation=None):
        """Classify intonation based on pitch patterns"""
        # Filter out extreme values (noise/silence)
        filtered_pitch = [p for p in pitch_values if 50 < p < 500]
        if len(filtered_pitch) < 50:
            return "Unclear", "Not enough clear data. Try speaking more clearly.", filtered_pitch, None

        seg_len = min(100, len(filtered_pitch))
        start_avg = np.mean(filtered_pitch[:seg_len])
        end_avg = np.mean(filtered_pitch[-seg_len:])
        median_pitch = np.median(filtered_pitch)
        ratio = (end_avg - start_avg) / start_avg if start_avg > 0 else 0

        if ratio > 0.10:
            result = "question"
        elif ratio < -0.10:
            result = "exclamation"
        else:
            result = "statement"

        # Generate feedback
        feedback = f"Median pitch: {median_pitch:.2f} Hz."
        if expected_intonation and result != expected_intonation:
            suggestions = {
                "exclamation": "Try emphasizing key words with a stronger drop in pitch.",
                "question": "Try raising your pitch more at the end.",
                "statement": "Keep your tone more even."
            }
            feedback += " " + suggestions.get(expected_intonation, "")
        
        return result, feedback, filtered_pitch, median_pitch
    
    def predict_intonation(self, audio_path, expected_intonation=None):
        """Predict voice intonation using both rule-based and ML approaches"""
        try:
            # Extract features
            features, filtered_pitch, median_pitch = self.extract_features(audio_path)
            
            # Rule-based classification
            rule_based_result, feedback, _, _ = self.classify_intonation(
                filtered_pitch if len(filtered_pitch) > 0 else [], expected_intonation
            )
            
            # ML-based classification (dummy implementation)
            with torch.no_grad():
                features_tensor = torch.FloatTensor(features)
                prediction = self.model(features_tensor)
                probabilities = torch.softmax(prediction, dim=1)
            
            # Map to emotions
            intonation_types = ['statement', 'question', 'exclamation']
            ml_predicted_idx = torch.argmax(probabilities, dim=1).item()
            ml_confidence = probabilities[0][ml_predicted_idx].item()
            ml_result = intonation_types[ml_predicted_idx]
            
            # Combine results (favor rule-based for now)
            final_result = rule_based_result if rule_based_result != "Unclear" else ml_result
            
            return {
                'intonation': final_result,
                'confidence': ml_confidence if final_result == ml_result else 0.7,
                'rule_based_result': rule_based_result,
                'ml_result': ml_result,
                'median_pitch': median_pitch,
                'feedback': feedback,
                'probabilities': probabilities.numpy().tolist()
            }
            
        except Exception as e:
            print(f"Error in intonation prediction: {e}")
            return {
                'intonation': 'statement', 
                'confidence': 0.0, 
                'error': str(e)
            }