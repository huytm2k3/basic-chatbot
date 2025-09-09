# backend/services/cache_service.py
import redis
import json
import hashlib
from typing import Optional, Any
from loguru import logger
import os
from dotenv import load_dotenv

load_dotenv()

class CacheService:
    def __init__(self):
        """Initialize Redis cache service"""
        try:
            self.redis_client = redis.StrictRedis(
                host=os.getenv('REDIS_HOST', 'localhost'),
                port=int(os.getenv('REDIS_PORT', 6379)),
                db=int(os.getenv('REDIS_DB', 0)),
                decode_responses=True
            )
            
            # Test connection
            self.redis_client.ping()
            logger.info("Redis cache connected successfully")
            
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}. Using in-memory cache.")
            self.redis_client = None
            self.memory_cache = {}
    
    def get(self, key: str) -> Optional[str]:
        """Get value from cache"""
        
        if self.redis_client:
            try:
                return self.redis_client.get(key)
            except Exception as e:
                logger.error(f"Cache get error: {e}")
                return None
        else:
            return self.memory_cache.get(key)
    
    def set(self, key: str, value: str, ttl: int = 3600) -> bool:
        """Set value in cache with TTL"""
        
        if self.redis_client:
            try:
                return self.redis_client.setex(key, ttl, value)
            except Exception as e:
                logger.error(f"Cache set error: {e}")
                return False
        else:
            self.memory_cache[key] = value
            return True
    
    def delete(self, key: str) -> bool:
        """Delete key from cache"""
        
        if self.redis_client:
            try:
                return self.redis_client.delete(key) > 0
            except Exception as e:
                logger.error(f"Cache delete error: {e}")
                return False
        else:
            if key in self.memory_cache:
                del self.memory_cache[key]
                return True
            return False
    
    def clear(self) -> bool:
        """Clear all cache"""
        
        if self.redis_client:
            try:
                return self.redis_client.flushdb()
            except Exception as e:
                logger.error(f"Cache clear error: {e}")
                return False
        else:
            self.memory_cache.clear()
            return True
    
    @staticmethod
    def generate_key(*args) -> str:
        """Generate cache key from arguments"""
        
        key_string = ":".join(str(arg) for arg in args)
        return hashlib.md5(key_string.encode()).hexdigest()