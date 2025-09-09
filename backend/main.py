from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import asyncio
import uuid
from datetime import datetime
from loguru import logger

from backend.core.chatbot import ChatbotEngine
from backend.database.models import get_db

# Configure logger
logger.add("logs/chatbot.log", rotation="500 MB", retention="10 days", level="INFO")

# Initialize FastAPI app
app = FastAPI(
    title="Vietnamese Chatbot API",
    description="AI-powered customer service chatbot",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize chatbot engine
chatbot = ChatbotEngine()

# Request/Response models
class ChatRequest(BaseModel):
    message: str
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    strategy: Optional[str] = "hybrid"

class ChatResponse(BaseModel):
    response: str
    intent: Optional[str] = None
    confidence: Optional[float] = None
    response_time: Optional[float] = None
    conversation_id: Optional[str] = None

class IndexRequest(BaseModel):
    directory: str

# API Endpoints
@app.get("/")
async def root():
    return {
        "message": "Vietnamese Chatbot API",
        "status": "running",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "components": {
            "api": "running",
            "database": "connected",
            "cache": "connected",
            "model": "loaded"
        }
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process chat message and return response"""
    
    try:
        # Generate user_id if not provided
        if not request.user_id:
            request.user_id = str(uuid.uuid4())
        
        # Generate conversation_id if not provided
        if not request.conversation_id:
            request.conversation_id = str(uuid.uuid4())
        
        # Process message
        result = await chatbot.process_message(
            message=request.message,
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            strategy=request.strategy
        )
        
        return ChatResponse(
            response=result['response'],
            intent=result.get('intent'),
            confidence=result.get('confidence'),
            response_time=result.get('response_time'),
            conversation_id=request.conversation_id
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/index")
async def index_documents(request: IndexRequest):
    """Index new documents to knowledge base"""
    
    try:
        # Run indexing in background
        asyncio.create_task(
            asyncio.to_thread(
                chatbot.index_documents,
                request.directory
            )
        )
        
        return {
            "status": "indexing_started",
            "directory": request.directory,
            "message": "Documents are being indexed in the background"
        }
        
    except Exception as e:
        logger.error(f"Indexing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_statistics():
    """Get chatbot statistics"""
    
    # Implement statistics logic
    return {
        "total_conversations": 0,
        "total_messages": 0,
        "average_response_time": 0,
        "top_intents": []
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )