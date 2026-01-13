"""LLM utility functions for calling Mistral AI and other LLM providers.

This module provides the core `call_llm` function that is used throughout the system
for LLM-based operations like translation, explanations, and analysis.
"""
from __future__ import annotations

import os
import time
from functools import wraps

try:
    # Mistral AI via LangChain
    from langchain_mistralai import ChatMistralAI
except Exception:
    ChatMistralAI = None


# Circuit breaker state
_circuit_breaker = {
    'failures': 0,
    'last_failure_time': 0,
    'state': 'closed',  # closed, open, half_open
    'threshold': 5,
    'timeout': 60  # seconds
}

def retry_with_backoff(max_retries: int = 3, base_delay: float = 2.0, max_delay: float = 30.0):
    """Retry decorator with exponential backoff"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Check circuit breaker
            if _circuit_breaker['state'] == 'open':
                if time.time() - _circuit_breaker['last_failure_time'] > _circuit_breaker['timeout']:
                    print("[CIRCUIT BREAKER] Entering half-open state")
                    _circuit_breaker['state'] = 'half_open'
                else:
                    raise Exception("Circuit breaker is OPEN - too many LLM failures. Wait before retrying.")
            
            last_exception = None
            for attempt in range(max_retries):
                try:
                    result = func(*args, **kwargs)
                    # Success - reset circuit breaker
                    if _circuit_breaker['state'] == 'half_open':
                        print("[CIRCUIT BREAKER] Success in half-open state - closing circuit")
                    if _circuit_breaker['failures'] > 0:
                        print(f"[CIRCUIT BREAKER] Resetting failure count from {_circuit_breaker['failures']} to 0")
                    _circuit_breaker['failures'] = 0
                    _circuit_breaker['state'] = 'closed'
                    return result
                except Exception as e:
                    last_exception = e
                    _circuit_breaker['failures'] += 1
                    _circuit_breaker['last_failure_time'] = time.time()
                    
                    if _circuit_breaker['failures'] >= _circuit_breaker['threshold']:
                        print(f"[CIRCUIT BREAKER] Opening circuit after {_circuit_breaker['failures']} failures")
                        _circuit_breaker['state'] = 'open'
                        raise Exception(f"Circuit breaker OPENED due to repeated failures: {e}")
                    
                    if attempt < max_retries - 1:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        print(f"[RETRY] Attempt {attempt + 1}/{max_retries} failed: {e}. Retrying in {delay}s...")
                        time.sleep(delay)
                    else:
                        print(f"[RETRY] All {max_retries} attempts failed")
            
            raise last_exception
        return wrapper
    return decorator

@retry_with_backoff(max_retries=3, base_delay=2.0, max_delay=30.0)
def call_llm(prompt: str, model: str = "open-mistral-7b", temperature: float = 0.0, timeout: int = None) -> str:
    """Call an LLM provider with timeout and retry support.

    Args:
        prompt: The prompt to send to the LLM
        model: Model name (default: open-mistral-7b)
        temperature: Sampling temperature (default: 0.0)
        timeout: Request timeout in seconds (default: from env RAG_LLM_TIMEOUT or 120)

    Preference order:
      1. Mistral AI via LangChain (if MISTRAL_API_KEY available)
      2. Fallback: return error message
    """
    # Get timeout from env or use default
    if timeout is None:
        timeout = int(os.getenv('RAG_LLM_TIMEOUT', 120))
    
    # 1) Mistral AI (Primary)
    mistral_key = os.getenv("MISTRAL_API_KEY")
    print(f"[DEBUG call_llm] Mistral API key present: {bool(mistral_key)}, ChatMistralAI available: {ChatMistralAI is not None}")
    if mistral_key and ChatMistralAI is not None:
        try:
            # Use Mistral model
            mistral_model = model if not model.startswith("gemini") else "open-mistral-7b"
            print(f"[DEBUG call_llm] Attempting Mistral call with model: {mistral_model}, timeout: {timeout}s")
            llm = ChatMistralAI(
                model=mistral_model,
                temperature=temperature,
                mistral_api_key=mistral_key,
                timeout=timeout,
                max_retries=0  # We handle retries with our decorator
            )
            resp = llm.invoke(prompt)
            if hasattr(resp, "content"):
                print(f"[DEBUG call_llm] Mistral SUCCESS, response length: {len(resp.content)}")
                return resp.content
            print(f"[DEBUG call_llm] Mistral SUCCESS (no .content), returning str")
            return str(resp)
        except Exception as e:
            print(f"[ERROR] Mistral call failed: {type(e).__name__}: {e}")
            # Re-raise to trigger retry logic
            raise
    
    # No Mistral key available
    raise Exception("No MISTRAL_API_KEY found in environment. Please set it in .env file.")

