"""Base configuration and validator classes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Generic, TypeVar
from enum import Enum
import json


# =============================================================================
# EXCEPTIONS
# =============================================================================

class GovernanceError(Exception):
    """Base exception for all framework errors."""
    pass


class ConfigurationError(GovernanceError):
    """Invalid configuration."""

    def __init__(self, message: str, field: str = None, value=None):
        self.field = field
        self.value = value
        super().__init__(message)


# =============================================================================
# BASE CONFIGURATION
# =============================================================================

@dataclass
class BaseAuditConfig:
    """Audit settings shared across all validators."""
    enabled: bool = True
    log_detections: bool = True
    include_context: bool = True
    context_chars: int = 50
    include_original_text: bool = False


@dataclass
class BasePerformanceConfig:
    """Performance settings shared across all validators."""
    batch_size: int = 100
    max_workers: int = 1
    timeout_seconds: Optional[float] = None


@dataclass
class BaseValidatorConfig(ABC):
    """
    Base configuration inherited by all validators.
    
    Subclasses:
        - PIIDetectorConfig
        - ToxicityDetectorConfig (future)
        - DeduplicationConfig (future)
    """
    name: str = "base"
    version: str = "1.0.0"
    enabled: bool = True
    min_confidence: float = 0.5
    audit: BaseAuditConfig = field(default_factory=BaseAuditConfig)
    performance: BasePerformanceConfig = field(default_factory=BasePerformanceConfig)
    
    def __post_init__(self):
        """Validate after initialization."""
        errors = self.validate()
        if errors:
            raise ConfigurationError(
                f"Invalid configuration: {'; '.join(errors)}"
            )
    
    def validate(self) -> List[str]:
        """
        Validate configuration values.
        
        Returns:
            List of error messages (empty if valid)
        """
        errors = []
        
        if not 0 <= self.min_confidence <= 1:
            errors.append("min_confidence must be between 0 and 1")
        
        if self.audit.context_chars < 0:
            errors.append("context_chars must be non-negative")
        
        if self.performance.batch_size < 1:
            errors.append("batch_size must be at least 1")
        
        if self.performance.max_workers < 1:
            errors.append("max_workers must be at least 1")
        
        return errors
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        def serialize(obj):
            if isinstance(obj, Enum):
                return obj.value
            elif isinstance(obj, set):
                return sorted([e.value if isinstance(e, Enum) else e for e in obj])
            elif hasattr(obj, '__dataclass_fields__'):
                return {k: serialize(v) for k, v in obj.__dict__.items()}
            elif isinstance(obj, dict):
                return {
                    (k.value if isinstance(k, Enum) else k): serialize(v)
                    for k, v in obj.items()
                }
            return obj
        
        return serialize(self)
    
    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BaseValidatorConfig':
        """
        Create config from dictionary.
        Override in subclasses for enum deserialization.
        """
        if 'audit' in data and isinstance(data['audit'], dict):
            data['audit'] = BaseAuditConfig(**data['audit'])
        
        if 'performance' in data and isinstance(data['performance'], dict):
            data['performance'] = BasePerformanceConfig(**data['performance'])
        
        return cls(**data)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'BaseValidatorConfig':
        """Create config from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    def merge(self, updates: Dict[str, Any]) -> 'BaseValidatorConfig':
        """
        Create new config with partial updates applied.
        
        Args:
            updates: Partial config dictionary
            
        Returns:
            New config instance with updates merged
        """
        current = self.to_dict()
        
        def deep_merge(base: Dict, new: Dict) -> Dict:
            result = base.copy()
            for k, v in new.items():
                if k in result and isinstance(result[k], dict) and isinstance(v, dict):
                    result[k] = deep_merge(result[k], v)
                else:
                    result[k] = v
            return result
        
        merged = deep_merge(current, updates)
        return self.__class__.from_dict(merged)


# =============================================================================
# BASE VALIDATOR
# =============================================================================

E = TypeVar('E')  # Entity type (PIIEntity, ToxicSpan, etc.)
R = TypeVar('R')  # Result type (DetectionResult, etc.)


class BaseValidator(ABC, Generic[E, R]):
    """
    Abstract base class for all validators.
    
    Type Parameters:
        E: Entity type returned by detect()
        R: Result type returned by process()
    
    Subclasses:
        - BasePIIDetector
        - BaseToxicityDetector (future)
        - BaseDeduplicator (future)
    """
    
    def __init__(self, config: BaseValidatorConfig):
        """
        Initialize validator with configuration.
        
        Args:
            config: Validator configuration
        """
        self.config = config
        self._stats: Dict[str, Any] = {}
        self._reset_stats()
    
    @abstractmethod
    def _reset_stats(self) -> None:
        """Reset internal statistics. Must be implemented."""
        pass
    
    @abstractmethod
    def detect(self, text: str) -> List[E]:
        """
        Detect issues in text.
        
        Args:
            text: Input text to validate
            
        Returns:
            List of detected entities
        """
        pass
    
    @abstractmethod
    def process(self, text: str) -> R:
        """
        Full processing pipeline.
        
        Args:
            text: Input text to validate
            
        Returns:
            Complete result object
        """
        pass
    
    def process_batch(self, texts: List[str]) -> List[R]:
        """
        Process multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of results
        """
        return [self.process(text) for text in texts]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return self._stats.copy()
    
    def reset_stats(self) -> None:
        """Reset statistics."""
        self._reset_stats()
    
    def get_config(self) -> BaseValidatorConfig:
        """Get current configuration."""
        return self.config
    
    def update_config(self, config: BaseValidatorConfig) -> None:
        """
        Update configuration.
        
        Args:
            config: New configuration
        """
        self.config = config