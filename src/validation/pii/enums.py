"""PII-specific enums and mappings."""

from enum import Enum
from typing import Dict, Set


class PIIType(Enum):
    """Types of PII detected."""
    # Contact
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    # Government IDs
    SSN = "SSN"                 # US Social Security Number
    # Financial
    CREDIT_CARD = "CREDIT_CARD"
    IBAN = "IBAN"
    # Network
    IP_V4 = "IP_V4"
    IP_V6 = "IP_V6"
    MAC_ADDRESS = "MAC_ADDRESS"
    # Other
    PASSPORT = "PASSPORT"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    VIN = "VIN"                 # Vehicle Identification Number

    # =========================================================================
    # Contextual entities
    # =========================================================================
    PERSON = "PERSON"
    LOCATION = "LOCATION"
    ORGANIZATION = "ORGANIZATION"
    DATE_CONTEXTUAL = "DATE_CONTEXTUAL"
    ADDRESS = "ADDRESS"

class AnonymizationMethod(Enum):
    """Available anonymization strategies."""
    REDACT = "redact"           # Replace with [TYPE_REDACTED]
    HASH = "hash"               # Replace with SHA-256 hash
    MASK = "mask"               # Partial masking (****1234)
    SUBSTITUTE = "substitute"   # Replace with synthetic data (random)



# =============================================================================
# TYPE SETS (for filtering)
# =============================================================================

REGEX_PII_TYPES: Set[PIIType] = {
    PIIType.EMAIL,
    PIIType.PHONE,
    PIIType.SSN,
    PIIType.CREDIT_CARD,
    PIIType.IBAN,
    PIIType.IP_V4,
    PIIType.IP_V6,
    PIIType.MAC_ADDRESS,
    PIIType.PASSPORT,
    PIIType.DATE_OF_BIRTH,
    PIIType.VIN,
}
"""PII types detected by regex patterns."""


NER_PII_TYPES: Set[PIIType] = {
    PIIType.PERSON,
    PIIType.LOCATION,
    PIIType.ORGANIZATION,
    PIIType.DATE_CONTEXTUAL,
    PIIType.ADDRESS,
}
"""PII types detected by NER models."""



# =============================================================================
# NER LABEL MAPPINGS
# =============================================================================

NER_ENTITY_MAPPING: Dict[str, PIIType] = {
    # spaCy labels
    "PERSON": PIIType.PERSON,
    "PER": PIIType.PERSON,
    "GPE": PIIType.LOCATION,
    "LOC": PIIType.LOCATION,
    "FAC": PIIType.LOCATION,
    "ORG": PIIType.ORGANIZATION,
    "NORP": PIIType.ORGANIZATION,
    "DATE": PIIType.DATE_CONTEXTUAL,
    # Transformers labels
    "LOCATION": PIIType.LOCATION,
    "ORGANIZATION": PIIType.ORGANIZATION,
}
"""Mapping from NER model labels to PIIType."""