# test_chatbot.py
import requests
import json
import time

# API endpoint
BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:", response.json())

def test_chat(message):
    """Test chat endpoint"""
    payload = {
        "message": message,
        "user_id": "test_user",
        "conversation_id": "test_conversation"
    }
    
    response = requests.post(f"{BASE_URL}/chat", json=payload)
    result = response.json()
    
    print(f"\nUser: {message}")
    print(f"Bot: {result['response']}")
    print(f"Intent: {result.get('intent', 'N/A')} (Confidence: {result.get('confidence', 0):.2f})")
    print(f"Response time: {result.get('response_time', 0):.2f}s")
    
    return result

def test_conversation():
    """Test a full conversation"""
    
    test_messages = [
        "Xin chào",
        "Tôi muốn mua điện thoại",
        "iPhone 15 Pro Max giá bao nhiêu?",
        "Có màu nào?",
        "Giao hàng mất bao lâu?",
        "Cảm ơn bạn"
    ]
    
    print("=" * 50)
    print("TESTING CHATBOT CONVERSATION")
    print("=" * 50)
    
    for message in test_messages:
        test_chat(message)
        time.sleep(1)  # Small delay between messages

if __name__ == "__main__":
    # Check health
    test_health()
    
    # Test conversation
    test_conversation()