"""
Cache Replacement Policies
==========================
Defines strategies to select which service to evict when the cache is full.
"""

import random
from typing import List, Dict
from .cache_manager import UAVCache


class CacheReplacementPolicy:
    """Base class for replacement policies."""
    
    def select_victim(self, cache: UAVCache, context: dict = None) -> str:
        """Returns the name of the service to evict."""
        raise NotImplementedError()


class RandomReplacement(CacheReplacementPolicy):
    """Evicts a random service (own RNG so the global stream stays untouched)."""
    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def select_victim(self, cache: UAVCache, context: dict = None) -> str:
        if not cache.services:
            return ""
        return self._rng.choice(list(cache.services.keys()))


class LRUReplacement(CacheReplacementPolicy):
    """Least Recently Used replacement."""
    def select_victim(self, cache: UAVCache, context: dict = None) -> str:
        if not cache.services:
            return ""
        # Find service with minimum last_accessed time
        victim = min(cache.services.keys(), key=lambda k: cache.services[k]['last_accessed'])
        return victim


class LFUReplacement(CacheReplacementPolicy):
    """Least Frequently Used replacement."""
    def select_victim(self, cache: UAVCache, context: dict = None) -> str:
        if not cache.services:
            return ""
        # Find service with minimum access_count
        victim = min(cache.services.keys(), key=lambda k: cache.services[k]['access_count'])
        return victim


class PredictiveReplacement(CacheReplacementPolicy):
    """
    Proposed Method: Evicts the service with the lowest Expected Future Popularity
    computed across all predicted future scenarios.
    """
    def select_victim(self, cache: UAVCache, context: dict = None) -> str:
        if not cache.services:
            return ""
            
        if not context or 'expected_popularities' not in context:
            # Fallback to LRU if prediction context is missing
            return LRUReplacement().select_victim(cache)
            
        expected_pop = context['expected_popularities'] # dict: service_name -> expected_requests
        
        # Find the currently cached service with the MINIMUM expected future popularity
        victim = min(cache.services.keys(), key=lambda k: expected_pop.get(k, 0.0))
        return victim
