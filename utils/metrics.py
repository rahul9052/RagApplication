"""
Metrics collection for monitoring and observability.
"""

import time
from typing import Dict, Optional, Callable
from functools import wraps
from dataclasses import dataclass, field
from collections import defaultdict

from config.settings import get_settings


@dataclass
class MetricData:
    """Container for metric data."""
    name: str
    value: float
    timestamp: float
    tags: Dict[str, str] = field(default_factory=dict)
    unit: str = ""


class MetricsCollector:
    """Collects and manages application metrics."""
    
    def __init__(self):
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = {}
        self._histograms: Dict[str, list] = defaultdict(list)
        self._settings = get_settings()
    
    def increment(self, name: str, value: float = 1.0, tags: Optional[Dict[str, str]] = None) -> None:
        """Increment a counter metric."""
        key = self._make_key(name, tags)
        self._counters[key] += value
    
    def set_gauge(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Set a gauge metric."""
        key = self._make_key(name, tags)
        self._gauges[key] = value
    
    def record_histogram(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a value in a histogram."""
        key = self._make_key(name, tags)
        self._histograms[key].append(value)
    
    def get_counter(self, name: str, tags: Optional[Dict[str, str]] = None) -> float:
        """Get counter value."""
        key = self._make_key(name, tags)
        return self._counters.get(key, 0.0)
    
    def get_gauge(self, name: str, tags: Optional[Dict[str, str]] = None) -> Optional[float]:
        """Get gauge value."""
        key = self._make_key(name, tags)
        return self._gauges.get(key)
    
    def get_histogram_stats(self, name: str, tags: Optional[Dict[str, str]] = None) -> Dict[str, float]:
        """Get histogram statistics."""
        key = self._make_key(name, tags)
        values = self._histograms.get(key, [])
        
        if not values:
            return {}
        
        sorted_values = sorted(values)
        n = len(values)
        
        return {
            "count": n,
            "sum": sum(values),
            "min": min(values),
            "max": max(values),
            "mean": sum(values) / n,
            "median": sorted_values[n // 2],
            "p95": sorted_values[int(n * 0.95)] if n > 0 else 0,
            "p99": sorted_values[int(n * 0.99)] if n > 0 else 0,
        }
    
    def reset(self) -> None:
        """Reset all metrics."""
        self._counters.clear()
        self._gauges.clear()
        self._histograms.clear()
    
    def _make_key(self, name: str, tags: Optional[Dict[str, str]]) -> str:
        """Create a unique key for a metric with tags."""
        if not tags:
            return name
        
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}{{{tag_str}}}"


# Global metrics collector instance
metrics = MetricsCollector()


def track_time(metric_name: str, tags: Optional[Dict[str, str]] = None):
    """Decorator to track function execution time."""
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                elapsed_time = time.time() - start_time
                metrics.record_histogram(metric_name, elapsed_time, tags)
                return result
            except Exception as e:
                elapsed_time = time.time() - start_time
                metrics.record_histogram(f"{metric_name}_error", elapsed_time, tags)
                metrics.increment(f"{metric_name}_errors", tags=tags)
                raise
        return wrapper
    return decorator


def track_counter(metric_name: str, tags: Optional[Dict[str, str]] = None):
    """Decorator to track function call count."""
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            metrics.increment(metric_name, tags=tags)
            return func(*args, **kwargs)
        return wrapper
    return decorator
