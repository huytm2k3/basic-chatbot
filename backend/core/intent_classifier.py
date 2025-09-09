# backend/core/intent_classifier.py
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from typing import Dict, List, Tuple
from loguru import logger

class IntentClassifier:
    def __init__(self):
        """Initialize Intent Classifier"""
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.model_path = Path("./models/intent_classifier")
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        # Load model if exists
        self.load_model()
        
        # If no model, train with default data
        if not self.model:
            self.train_default()
    
    def train(self, training_data: List[Dict]) -> None:
        """Train intent classifier
        
        Args:
            training_data: List of {"text": str, "intent": str}
        """
        
        logger.info(f"Training intent classifier with {len(training_data)} samples")
        
        # Prepare data
        texts = [item['text'] for item in training_data]
        intents = [item['intent'] for item in training_data]
        
        # Initialize vectorizer and encoder
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            ngram_range=(1, 2),
            min_df=1,
            lowercase=True
        )
        
        self.label_encoder = LabelEncoder()
        
        # Transform data
        X = self.vectorizer.fit_transform(texts)
        y = self.label_encoder.fit_transform(intents)
        
        # Train SVM classifier
        self.model = SVC(
            kernel='linear',
            probability=True,
            C=1.0,
            random_state=42
        )
        
        self.model.fit(X, y)
        
        # Save model
        self.save_model()
        
        # Evaluate
        train_score = self.model.score(X, y)
        logger.info(f"Training accuracy: {train_score:.2f}")
    
    def train_default(self) -> None:
        """Train with default Vietnamese customer service data"""
        
        default_data = [
            # Greetings
            {"text": "xin chào", "intent": "greeting"},
            {"text": "hello", "intent": "greeting"},
            {"text": "chào bạn", "intent": "greeting"},
            {"text": "chào shop", "intent": "greeting"},
            
            # Purchase intent
            {"text": "tôi muốn mua", "intent": "purchase"},
            {"text": "mua hàng", "intent": "purchase"},
            {"text": "đặt hàng", "intent": "purchase"},
            {"text": "order", "intent": "purchase"},
            
            # Price inquiry
            {"text": "giá bao nhiêu", "intent": "price_check"},
            {"text": "bao nhiêu tiền", "intent": "price_check"},
            {"text": "giá cả", "intent": "price_check"},
            {"text": "chi phí", "intent": "price_check"},
            
            # Product inquiry
            {"text": "có hàng không", "intent": "product_inquiry"},
            {"text": "còn hàng không", "intent": "product_inquiry"},
            {"text": "sản phẩm này", "intent": "product_inquiry"},
            {"text": "thông tin sản phẩm", "intent": "product_inquiry"},
            
            # Order tracking
            {"text": "kiểm tra đơn hàng", "intent": "order_tracking"},
            {"text": "đơn hàng của tôi", "intent": "order_tracking"},
            {"text": "tình trạng đơn hàng", "intent": "order_tracking"},
            {"text": "tracking", "intent": "order_tracking"},
            
            # Shipping
            {"text": "giao hàng", "intent": "shipping"},
            {"text": "vận chuyển", "intent": "shipping"},
            {"text": "ship hàng", "intent": "shipping"},
            {"text": "phí ship", "intent": "shipping"},
            
            # Return/Exchange
            {"text": "đổi trả", "intent": "return"},
            {"text": "trả hàng", "intent": "return"},
            {"text": "hoàn tiền", "intent": "return"},
            {"text": "đổi sản phẩm", "intent": "return"},
            
            # Complaints
            {"text": "khiếu nại", "intent": "complaint"},
            {"text": "không hài lòng", "intent": "complaint"},
            {"text": "sản phẩm lỗi", "intent": "complaint"},
            {"text": "hàng kém chất lượng", "intent": "complaint"},
            
            # Thanks
            {"text": "cảm ơn", "intent": "thanks"},
            {"text": "thank you", "intent": "thanks"},
            {"text": "cám ơn shop", "intent": "thanks"},
            {"text": "thanks", "intent": "thanks"},
            
            # Goodbye
            {"text": "tạm biệt", "intent": "goodbye"},
            {"text": "bye", "intent": "goodbye"},
            {"text": "goodbye", "intent": "goodbye"},
            {"text": "hẹn gặp lại", "intent": "goodbye"}
        ]
        
        self.train(default_data)
    
    def classify(self, text: str) -> Dict:
        """Classify intent of given text"""
        
        if not self.model:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'all_scores': {}
            }
        
        try:
            # Vectorize text
            X = self.vectorizer.transform([text])
            
            # Predict
            prediction = self.model.predict(X)[0]
            probabilities = self.model.predict_proba(X)[0]
            
            # Get intent name
            intent = self.label_encoder.inverse_transform([prediction])[0]
            confidence = max(probabilities)
            
            # Get all scores
            all_scores = {
                self.label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            
            return {
                'intent': intent,
                'confidence': float(confidence),
                'all_scores': all_scores
            }
            
        except Exception as e:
            logger.error(f"Error classifying intent: {e}")
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'all_scores': {},
                'error': str(e)
            }
    
    def save_model(self) -> None:
        """Save model to disk"""
        
        if self.model:
            joblib.dump(self.model, self.model_path / "model.pkl")
            joblib.dump(self.vectorizer, self.model_path / "vectorizer.pkl")
            joblib.dump(self.label_encoder, self.model_path / "label_encoder.pkl")
            logger.info(f"Model saved to {self.model_path}")
    
    def load_model(self) -> bool:
        """Load model from disk"""
        
        model_file = self.model_path / "model.pkl"
        vectorizer_file = self.model_path / "vectorizer.pkl"
        encoder_file = self.model_path / "label_encoder.pkl"
        
        if model_file.exists() and vectorizer_file.exists() and encoder_file.exists():
            try:
                self.model = joblib.load(model_file)
                self.vectorizer = joblib.load(vectorizer_file)
                self.label_encoder = joblib.load(encoder_file)
                logger.info("Model loaded successfully")
                return True
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                return False
        
        return False