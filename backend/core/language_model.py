# backend/core/language_model.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional, Dict, Any
import time
from loguru import logger
import os

class VietnameseLLM:
    def __init__(self, model_name: Optional[str] = None):
        """Initialize Vietnamese Language Model"""
        # Use smaller model for faster inference
        self.model_name = model_name or "VietAI/gpt-neo-1.3B-vietnamese-news"
        
        logger.info(f"Loading model: {self.model_name}")
        
        # Check if CUDA is available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Load model with optimization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True
            )
            
            # Move to device
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Set pad token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            # Fallback to a simpler approach
            self.model = None
            self.tokenizer = None
    
    def generate(
        self,
        prompt: str,
        max_length: int = 150,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate response from prompt"""
        
        if not self.model or not self.tokenizer:
            return {
                "response": "Xin lỗi, hệ thống đang bảo trì. Vui lòng thử lại sau.",
                "error": "Model not loaded",
                "response_time": 0
            }
        
        start_time = time.time()
        
        try:
            # Prepare prompt with context
            if context:
                full_prompt = f"""Bối cảnh: {context}
                
Khách hàng: {prompt}
Trợ lý:"""
            else:
                full_prompt = f"Khách hàng: {prompt}\nTrợ lý:"
            
            # Tokenize
            inputs = self.tokenizer.encode(
                full_prompt,
                return_tensors="pt",
                max_length=512,
                truncation=True
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=inputs.shape[1] + max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    early_stopping=True
                )
            
            # Decode
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the assistant's response
            if "Trợ lý:" in response:
                response = response.split("Trợ lý:")[-1].strip()
            else:
                response = response[len(full_prompt):].strip()
            
            response_time = time.time() - start_time
            
            return {
                "response": response,
                "response_time": response_time,
                "model": self.model_name
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "response": "Xin lỗi, tôi không thể xử lý yêu cầu này. Vui lòng thử lại.",
                "error": str(e),
                "response_time": time.time() - start_time
            }

# Simplified response generator for quick responses
class SimpleResponseGenerator:
    """Fallback response generator using templates"""
    
    def __init__(self):
        self.templates = {
            "greeting": [
                "Xin chào! Tôi có thể giúp gì cho bạn?",
                "Chào bạn! Rất vui được hỗ trợ bạn hôm nay.",
                "Xin chào! Bạn cần tôi hỗ trợ gì ạ?"
            ],
            "thanks": [
                "Rất vui được giúp bạn! Chúc bạn một ngày tốt lành!",
                "Cảm ơn bạn! Nếu cần hỗ trợ thêm, đừng ngần ngại liên hệ nhé!",
                "Không có chi! Luôn sẵn sàng hỗ trợ bạn!"
            ],
            "goodbye": [
                "Tạm biệt! Hẹn gặp lại bạn!",
                "Chúc bạn một ngày tuyệt vời!",
                "Tạm biệt và chăm sóc sức khỏe nhé!"
            ],
            "unknown": [
                "Xin lỗi, tôi chưa hiểu rõ câu hỏi của bạn. Bạn có thể diễn đạt lại được không?",
                "Tôi cần thêm thông tin để có thể hỗ trợ bạn tốt hơn.",
                "Bạn có thể cho tôi biết cụ thể hơn được không?"
            ]
        }
    
    def generate(self, intent: str, context: Dict = None) -> str:
        """Generate response based on intent"""
        import random
        
        if intent in self.templates:
            return random.choice(self.templates[intent])
        
        return random.choice(self.templates["unknown"])