"""
Lexical Toxicity Detector.

Simple word matching using LDNOOBW wordlist:
- LDNOOBW: https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words
"""

import re
import urllib.request
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from .base import BaseToxicityDetector
from validation.toxicity.config import ToxicityDetectorConfig
from validation.toxicity.models import ToxicSpan
from validation.toxicity.enums import ToxicityType, ToxicityLevel

logger = logging.getLogger(__name__)

# Cache directory
CACHE_DIR = Path(__file__).parent / ".wordlist_cache"

# External wordlist URLs
LDNOOBW_URL = "https://raw.githubusercontent.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/en"


@dataclass
class BadWord:
    """A word with optional category and source."""
    word: str
    category: Optional[str] = None
    source: str = "unknown"


def _fetch_url(url: str, timeout: int = 10) -> str:
    """Fetch content from URL."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode('utf-8')


def _load_ldnoobw() -> List[BadWord]:
    """Load LDNOOBW wordlist."""
    cache_path = CACHE_DIR / "ldnoobw.txt"

    # Try cache
    if cache_path.exists():
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                return [BadWord(word=line.strip().lower(), category="profanity", source="ldnoobw")
                        for line in f if line.strip()]
        except Exception as e:
            logger.warning(f"Failed to load LDNOOBW cache: {e}")

    # Download
    try:
        content = _fetch_url(LDNOOBW_URL)
        words = [BadWord(word=line.strip().lower(), category="profanity", source="ldnoobw")
                 for line in content.splitlines() if line.strip()]

        # Cache
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(w.word for w in words))

        return words
    except Exception as e:
        logger.warning(f"Failed to download LDNOOBW: {e}")
        return []


def load_all_wordlists() -> Dict[str, BadWord]:
    """Load all wordlists and merge into a dictionary."""
    words: Dict[str, BadWord] = {}

    # Load LDNOOBW
    for w in _load_ldnoobw():
        if w.word:
            words[w.word] = w

    return words


class LexicalToxicityDetector(BaseToxicityDetector):
    """Simple word-based toxicity detector using LDNOOBW and HurtLex wordlists."""

    def __init__(self, config: ToxicityDetectorConfig = None):
        super().__init__(config)
        self._bad_words: Dict[str, BadWord] = load_all_wordlists()
        logger.info(f"Loaded {len(self._bad_words)} words from wordlists")

    def detect(self, text: str) -> List[ToxicSpan]:
        """Find bad words in text."""
        if not text or not self._bad_words:
            return []

        spans = []
        text_lower = text.lower()

        for word, info in self._bad_words.items():
            pattern = rf'\b{re.escape(word)}\b'
            for match in re.finditer(pattern, text_lower, re.IGNORECASE):
                span = ToxicSpan(
                    text=text[match.start():match.end()],
                    toxicity_type=ToxicityType.PROFANITY,
                    start=match.start(),
                    end=match.end(),
                    confidence=0.8,
                    level=ToxicityLevel.MEDIUM,
                    detector="lexical",
                    category=info.category,
                )
                spans.append(span)

        return spans

    def is_clean(self, text: str) -> bool:
        """Check if text contains no bad words."""
        return len(self.detect(text)) == 0

    def get_severity_score(self, text: str) -> float:
        """Return 0.8 if any bad words found, else 0.0."""
        return 0.8 if self.detect(text) else 0.0
