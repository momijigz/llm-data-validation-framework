"""Data models for toxicity detection results."""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Set

from .enums import ToxicityType, ToxicityLevel


@dataclass
class ToxicSpan:
    """
    A single detected toxic span within text.

    Attributes:
        text: The matched toxic text
        toxicity_type: Type of toxicity detected
        start: Start position in source text
        end: End position in source text
        confidence: Detection confidence (0.0 - 1.0)
        level: Severity level based on confidence
        detector: Which detector found it (lexical, perspective, hatebert)
        context: Surrounding text for audit
        matched_pattern: Pattern/term that triggered detection (for lexical)
        category: Category within type (e.g., racial slur within HATE_SPEECH)
        votes: Number of detectors that agreed (for voting ensemble)
        voting_detectors: List of detector names that voted for this span
        individual_confidences: Confidence scores from each detector
    """
    text: str
    toxicity_type: ToxicityType
    start: int
    end: int
    confidence: float = 1.0
    level: ToxicityLevel = ToxicityLevel.MEDIUM
    detector: str = "lexical"
    context: str = ""
    matched_pattern: Optional[str] = None
    category: Optional[str] = None
    votes: int = 0
    voting_detectors: List[str] = field(default_factory=list)
    individual_confidences: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize for API response."""
        return {
            "text": self.text,
            "toxicity_type": self.toxicity_type.value,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "level": self.level.value,
            "detector": self.detector,
            "context": self.context,
            "matched_pattern": self.matched_pattern,
            "category": self.category,
            "votes": self.votes,
            "voting_detectors": self.voting_detectors,
            "individual_confidences": self.individual_confidences,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ToxicSpan':
        """Create from dictionary."""
        data = data.copy()
        if 'toxicity_type' in data and isinstance(data['toxicity_type'], str):
            data['toxicity_type'] = ToxicityType(data['toxicity_type'])
        if 'level' in data and isinstance(data['level'], str):
            data['level'] = ToxicityLevel(data['level'])
        return cls(**data)

    def __len__(self) -> int:
        """Length of matched text."""
        return len(self.text)


@dataclass
class ToxicityScores:
    """
    Multi-dimensional toxicity scores for a text.

    Mirrors Perspective API dimensions for consistency.
    """
    toxicity: float = 0.0
    severe_toxicity: float = 0.0
    identity_attack: float = 0.0
    insult: float = 0.0
    profanity: float = 0.0
    threat: float = 0.0

    def max_score(self) -> float:
        """Return the highest score across all dimensions."""
        return max(
            self.toxicity,
            self.severe_toxicity,
            self.identity_attack,
            self.insult,
            self.profanity,
            self.threat,
        )

    def to_dict(self) -> Dict[str, float]:
        """Serialize to dictionary."""
        return {
            "toxicity": self.toxicity,
            "severe_toxicity": self.severe_toxicity,
            "identity_attack": self.identity_attack,
            "insult": self.insult,
            "profanity": self.profanity,
            "threat": self.threat,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> 'ToxicityScores':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class ToxicityResult:
    """
    Complete result from toxicity detection pipeline.

    Attributes:
        text: Source text (if audit enabled)
        is_toxic: Whether content is considered toxic (above threshold)
        toxicity_level: Overall severity level
        confidence: Aggregate confidence score
        scores: Multi-dimensional toxicity scores
        spans: List of detected ToxicSpan objects
        filtered_text: Text with toxic content redacted (if enabled)
        stats: Detection statistics
        cascade_stages_run: Which cascade stages were executed
    """
    text: str
    is_toxic: bool = False
    toxicity_level: ToxicityLevel = ToxicityLevel.NONE
    confidence: float = 0.0
    scores: ToxicityScores = field(default_factory=ToxicityScores)
    spans: List[ToxicSpan] = field(default_factory=list)
    filtered_text: Optional[str] = None
    stats: Dict[str, Any] = field(default_factory=dict)
    cascade_stages_run: List[int] = field(default_factory=list)

    @property
    def has_toxicity(self) -> bool:
        """Whether any toxicity was detected."""
        return len(self.spans) > 0 or self.is_toxic

    @property
    def span_count(self) -> int:
        """Number of toxic spans detected."""
        return len(self.spans)

    @property
    def toxicity_types_found(self) -> List[ToxicityType]:
        """Unique toxicity types detected."""
        return list(set(s.toxicity_type for s in self.spans))

    def get_spans_by_type(self, toxicity_type: ToxicityType) -> List[ToxicSpan]:
        """Filter spans by type."""
        return [s for s in self.spans if s.toxicity_type == toxicity_type]

    def get_spans_by_level(self, min_level: ToxicityLevel) -> List[ToxicSpan]:
        """Filter spans by minimum severity level."""
        level_order = [ToxicityLevel.NONE, ToxicityLevel.LOW, ToxicityLevel.MEDIUM,
                       ToxicityLevel.HIGH, ToxicityLevel.SEVERE]
        min_idx = level_order.index(min_level)
        return [s for s in self.spans if level_order.index(s.level) >= min_idx]

    def get_high_confidence_spans(self, threshold: float = 0.8) -> List[ToxicSpan]:
        """Filter spans by confidence threshold."""
        return [s for s in self.spans if s.confidence >= threshold]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize for API response."""
        return {
            "is_toxic": self.is_toxic,
            "has_toxicity": self.has_toxicity,
            "toxicity_level": self.toxicity_level.value,
            "confidence": self.confidence,
            "scores": self.scores.to_dict(),
            "span_count": self.span_count,
            "toxicity_types_found": [t.value for t in self.toxicity_types_found],
            "spans": [s.to_dict() for s in self.spans],
            "filtered_text": self.filtered_text,
            "stats": self.stats,
            "cascade_stages_run": self.cascade_stages_run,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ToxicityResult':
        """Create from dictionary."""
        data = data.copy()
        if 'spans' in data:
            data['spans'] = [
                ToxicSpan.from_dict(s) if isinstance(s, dict) else s
                for s in data['spans']
            ]
        if 'scores' in data and isinstance(data['scores'], dict):
            data['scores'] = ToxicityScores.from_dict(data['scores'])
        if 'toxicity_level' in data and isinstance(data['toxicity_level'], str):
            data['toxicity_level'] = ToxicityLevel(data['toxicity_level'])
        # Remove computed properties
        data.pop('has_toxicity', None)
        data.pop('span_count', None)
        data.pop('toxicity_types_found', None)
        return cls(**data)

    def __len__(self) -> int:
        """Number of spans."""
        return len(self.spans)

    def __bool__(self) -> bool:
        """True if toxic content detected."""
        return self.has_toxicity
