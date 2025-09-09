# backend/core/chatbot.py
from typing import Dict, Any, Optional, List
import time
import json
from datetime import datetime
from loguru import logger

from backend.core.rag import RAGSystem
from backend.core.language_model import VietnameseLLM, SimpleResponseGenerator
from backend.core.intent_classifier import IntentClassifier
from backend.services.cache_service import CacheService
from backend.database.models import Message, Conversation, get_db

class ChatbotEngine:
    def __init__(self):
        """Initialize Chatbot Engine with all components"""
        logger.info("Initializing Chatbot Engine...")
        
        # Initialize components
        self.rag_system = RAGSystem()
        self.llm = VietnameseLLM()
        self.simple_generator = SimpleResponseGenerator()
        self.intent_classifier = IntentClassifier()
        self.cache = CacheService()
        
        # Load RAG system if exists
        if not self.rag_system.load():
            logger.warning("No existing vectorstore found. Please index documents first.")
        
        # Response strategies
        self.response_strategies = {
            'rag': self._rag_response,
            'llm': self._llm_response,
            'template': self._template_response,
            'hybrid': self._hybrid_response
        }
        
        logger.info("Chatbot Engine initialized successfully")
    
    async def process_message(
        self,
        message: str,
        user_id: str,
        conversation_id: Optional[str] = None,
        strategy: str = 'hybrid'
    ) -> Dict[str, Any]:
        """Process user message and generate response"""
        
        start_time = time.time()
        
        # Check cache first
        cache_key = f"response:{hash(message)}"
        cached_response = self.cache.get(cache_key)
        
        if cached_response:
            logger.info("Using cached response")
            return json.loads(cached_response)
        
        # Classify intent
        intent_result = self.intent_classifier.classify(message)
        intent = intent_result['intent']
        confidence = intent_result['confidence']
        
        logger.info(f"Intent: {intent}, Confidence: {confidence:.2f}")
        
        # Get conversation context
        context = await self._get_context(user_id, conversation_id)
        
        # Choose response strategy
        if strategy not in self.response_strategies:
            strategy = 'hybrid'
        
        response_data = await self.response_strategies[strategy](
            message, intent, confidence, context
        )
        
        # Add metadata
        response_data.update({
            'intent': intent,
            'confidence': confidence,
            'response_time': time.time() - start_time,
            'strategy': strategy,
            'timestamp': datetime.utcnow().isoformat()
        })
        
        # Cache response
        self.cache.set(cache_key, json.dumps(response_data), ttl=3600)
        
        # Save to database
        await self._save_message(
            user_id, conversation_id, message, response_data
        )
        
        return response_data
    
    async def _hybrid_response(
        self,
        message: str,
        intent: str,
        confidence: float,
        context: Dict
    ) -> Dict[str, Any]:
        """Hybrid response strategy combining all methods"""
        
        # High confidence + simple intents -> use templates
        if confidence > 0.9 and intent in ['greeting', 'thanks', 'goodbye']:
            return await self._template_response(message, intent, confidence, context)
        
        # Medium-high confidence -> try RAG first
        if confidence > 0.6:
            rag_response = await self._rag_response(message, intent, confidence, context)
            
            # If RAG has good results, use it
            if rag_response.get('rag_score', 0) > 0.7:
                return rag_response
        
        # Otherwise, use LLM with RAG context
        return await self._llm_response(message, intent, confidence, context)
    
    async def _rag_response(
        self,
        message: str,
        intent: str,
        confidence: float,
        context: Dict
    ) -> Dict[str, Any]:
        """Generate response using RAG system"""
        
        # Search relevant documents
        search_results = self.rag_system.search(message, k=3)
        
        if not search_results:
            return {
                'response': "Xin lỗi, tôi không tìm thấy thông tin phù hợp.",
                'method': 'rag',
                'rag_score': 0
            }
        
        # Get best result
        best_result = search_results[0]
        
        # If score is good enough, use the content directly
        if best_result['score'] < 1.0:  # Lower score is better for L2 distance
            response = best_result['content']
            
            # Clean up response if it's Q&A format
            if "Trả lời:" in response:
                response = response.split("Trả lời:")[-1].strip()
            
            return {
                'response': response,
                'method': 'rag',
                'rag_score': 1.0 / (1.0 + best_result['score']),  # Convert to similarity
                'sources': [r['metadata']['source'] for r in search_results[:2]]
            }
        
        # If score not good enough, prepare context for LLM
        rag_context = "\n".join([r['content'] for r in search_results[:3]])
        
        return await self._llm_response(
            message, intent, confidence,
            {**context, 'rag_context': rag_context}
        )
    
    async def _llm_response(
        self,
        message: str,
        intent: str,
        confidence: float,
        context: Dict
    ) -> Dict[str, Any]:
        """Generate response using Language Model"""
        
        # Prepare context
        llm_context = context.get('rag_context', '')
        
        if context.get('history'):
            history_text = "\n".join([
                f"User: {h['user']}\nAssistant: {h['assistant']}"
                for h in context['history'][-3:]
            ])
            llm_context = f"{history_text}\n\n{llm_context}"
        
        # Generate response
        llm_result = self.llm.generate(
            prompt=message,
            context=llm_context,
            max_length=150,
            temperature=0.7
        )
        
        return {
            'response': llm_result['response'],
            'method': 'llm',
            'model': llm_result.get('model', 'unknown')
        }
    
    async def _template_response(
        self,
        message: str,
        intent: str,
        confidence: float,
        context: Dict
    ) -> Dict[str, Any]:
        """Generate response using templates"""
        
        response = self.simple_generator.generate(intent, context)
        
        return {
            'response': response,
            'method': 'template',
            'template_intent': intent
        }
    
    async def _get_context(
        self,
        user_id: str,
        conversation_id: Optional[str]
    ) -> Dict:
        """Get conversation context"""
        
        context = {
            'user_id': user_id,
            'conversation_id': conversation_id,
            'history': []
        }
        
        if conversation_id:
            # Get last 5 messages from cache or database
            cache_key = f"context:{conversation_id}"
            cached_context = self.cache.get(cache_key)
            
            if cached_context:
                context['history'] = json.loads(cached_context)
            else:
                # Fetch from database
                # ... database query logic ...
                pass
        
        return context
    
    async def _save_message(
        self,
        user_id: str,
        conversation_id: Optional[str],
        message: str,
        response_data: Dict
    ):
        """Save message to database"""
        
        # Save to database asynchronously
        # ... database save logic ...
        pass
    
    def index_documents(self, directory: str):
        """Index new documents to RAG system"""
        
        documents = self.rag_system.load_documents(directory)
        self.rag_system.process_documents(documents)
        self.rag_system.save()
        
        logger.info(f"Indexed {len(documents)} documents successfully")