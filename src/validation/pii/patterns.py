"""Regex patterns and confidence scores for PII detection."""

from typing import Dict

from .enums import PIIType


# =============================================================================
# CONFIDENCE SCORES
# =============================================================================

CONFIDENCE_SCORES: Dict[PIIType, float] = {
    PIIType.SSN: 0.95,
    PIIType.CREDIT_CARD: 0.85,
    PIIType.IBAN: 0.95,
    PIIType.EMAIL: 0.95,
    PIIType.PHONE: 0.80,
    PIIType.IP_V4: 0.90,
    PIIType.IP_V6: 0.95,
    PIIType.MAC_ADDRESS: 0.90,
    PIIType.PASSPORT: 0.75,
    PIIType.DATE_OF_BIRTH: 0.60,
    PIIType.VIN: 0.90,
}
"""
Base confidence scores per PII type.

Higher = more specific pattern, fewer false positives.
Lower = more generic pattern, more false positives.

Scores adjusted at runtime by:
    - Checksum validation pass: +0.10
    - Checksum validation fail: -0.25
"""


# =============================================================================
# REGEX PATTERNS
# =============================================================================

PATTERNS: Dict[PIIType, str] = {
    # -------------------------------------------------------------------------
    # Contact Information
    # -------------------------------------------------------------------------
    PIIType.EMAIL: (
        r'\b[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@'
        r'[A-Za-z0-9][A-Za-z0-9.-]{0,252}\.[A-Za-z]{2,63}\b'
    ),
    # Matches: john.doe@example.com, user+tag@sub.domain.org
    # Rejects: @example.com, user@, user@.com
    
    PIIType.PHONE: (
        r'(?:'
        # International: +CC followed by 6-14 digits with separators
        r'\+[1-9]\d{0,2}[-.\s]?(?:\d[-.\s]?){6,14}\d'
        # US/CA with optional +1: (NXX) NXX-XXXX or NXX-NXX-XXXX
        r'|(?:\+?1[-.\s]?)?(?:\([2-9]\d{2}\)|[2-9]\d{2})[-.\s]?\d{3}[-.\s]?\d{4}'
        # Toll-free: 1?-8XX-NXX-XXXX
        r'|(?:\+?1[-.\s]?)?8(?:00|33|44|55|66|77|88)[-.\s]?\d{3}[-.\s]?\d{4}'
        # 7-digit local: NXX-XXXX (only with separator to reduce FPs)
        r'|[2-9]\d{2}[-.]\d{4}'
        r')\b'
    ),
    # Matches: 555-123-4567, (555) 123-4567, +1 555 123 4567
    # Matches: +44 20 7946 0958, +49-30-12345678
    # Matches: 1-800-555-0199, 888-555-0123 (toll-free)
    # Matches: 555-0199 (7-digit local with separator)
    # Rejects: 000-000-0000, bare 7-digit without separator
    
    # -------------------------------------------------------------------------
    # Government IDs
    # -------------------------------------------------------------------------
    PIIType.SSN: (
        r'\b(?!000|666|9\d{2})\d{3}[-\s]?(?!00)\d{2}[-\s]?(?!0000)\d{4}\b'
    ),
    # Matches: 123-45-6789, 123 45 6789, 123456789
    # Rejects: 000-xx-xxxx, 666-xx-xxxx, 9xx-xx-xxxx (invalid)
    # Rejects: xxx-00-xxxx, xxx-xx-0000 (invalid)
    
    # -------------------------------------------------------------------------
    # Financial
    # -------------------------------------------------------------------------
    PIIType.CREDIT_CARD: (
        r'\b(?:'
        r'4\d{3}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}'           # Visa 16
        r'|4\d{3}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{1}'          # Visa 13
        r'|5[1-5]\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}'     # MasterCard
        r'|3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}'                 # Amex
        r'|6(?:011|5\d{2})[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}' # Discover
        r')\b'
    ),
    # Matches: 4111-1111-1111-1111 (Visa), 5500-0000-0000-0004 (MC)
    # Matches: 3400-000000-00009 (Amex), 6011-0000-0000-0004 (Discover)
    # Note: Should be validated with Luhn algorithm
    
    PIIType.IBAN: (
        r'\b[A-Z]{2}\d{2}[-\s]?(?:[A-Z0-9]{4}[-\s]?){2,7}[A-Z0-9]{1,4}\b'
    ),
    # Matches: DE89 3704 0044 0532 0130 00, GB82WEST12345698765432
    # Format: 2 letters (country) + 2 digits (check) + up to 30 alphanumeric
    # Note: Should be validated with mod-97 algorithm
    
    # -------------------------------------------------------------------------
    # Network
    # -------------------------------------------------------------------------
    PIIType.IP_V4: (
        r'\b(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}'
        r'(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\b'
    ),
    # Matches: 192.168.1.1, 10.0.0.1, 255.255.255.255
    # Rejects: 256.1.1.1, 1.2.3.456 (invalid octets)
    
    PIIType.IP_V6: (
        r'\b(?:'
        r'(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}'          # Full
        r'|(?:[0-9A-Fa-f]{1,4}:){1,7}:'                       # Trailing ::
        r'|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}'      # :: in middle
        r'|::(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4}'     # Leading ::
        r')\b'
    ),
    # Matches: 2001:0db8:85a3:0000:0000:8a2e:0370:7334
    # Matches: ::1, fe80::1, 2001:db8::1
    
    PIIType.MAC_ADDRESS: (
        r'\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b'
    ),
    # Matches: 00:1A:2B:3C:4D:5E, 00-1A-2B-3C-4D-5E
    
    # -------------------------------------------------------------------------
    # Other Identifiers
    # -------------------------------------------------------------------------
    PIIType.PASSPORT: (
        r'\b(?:'
        r'[A-Z]{1,2}\d{6,8}'       # US (A+8), Canada (AB+6), India (A+7), Australia (A/AB+7), Germany (C+8)
        r'|\d{9}'                    # UK, some others (9 digits)
        r'|\d{2}[A-Z]{2}\d{5}'      # France (2 digits + 2 letters + 5 digits)
        r')\b'
    ),
    # Matches: A12345678 (US), AB123456 (Canada), A1234567 (India)
    # Matches: 123456789 (UK), 12AB12345 (France)
    # Note: Covers common international formats
    
    PIIType.DATE_OF_BIRTH: (
        r'\b(?:'
        r'(?:0[1-9]|1[0-2])[/\-](?:0[1-9]|[12]\d|3[01])[/\-](?:19|20)\d{2}'  # MM/DD/YYYY
        r'|(?:0[1-9]|[12]\d|3[01])[/\-](?:0[1-9]|1[0-2])[/\-](?:19|20)\d{2}' # DD/MM/YYYY
        r'|(?:19|20)\d{2}[/\-](?:0[1-9]|1[0-2])[/\-](?:0[1-9]|[12]\d|3[01])' # YYYY-MM-DD
        r')\b'
    ),
    # Matches: 01/15/1990, 15-01-1990, 1990-01-15
    # Rejects: 13/01/1990 (invalid month), 01/32/1990 (invalid day)
    # Note: High false positive rate - any date could match
    
    PIIType.VIN: (
        r'\b[A-HJ-NPR-Z0-9]{17}\b'
    ),
    # Matches: 1HGBH41JXMN109186
    # 17 characters, excludes I, O, Q (ambiguous)
}
"""
Regex patterns for each PII type.

Pattern Design Principles:
    1. Use word boundaries (\b) to avoid partial matches
    2. Reject known invalid formats (000 SSN, 256 IP octet)
    3. Support common separators (-, ., space)
    4. Balance precision vs recall

Patterns requiring additional validation:
    - CREDIT_CARD: Luhn algorithm
    - IBAN: mod-97 checksum
"""


# =============================================================================
# SYNTHETIC DATA GENERATORS
# =============================================================================

from utils.generators import (
    GeneratorRegistry,
    random_digits,
    random_int,
    random_choice,
    generate_safe_email,
    generate_safe_phone_us,
    generate_safe_ipv4,
)

pii_generators: GeneratorRegistry[PIIType] = GeneratorRegistry()
"""Registry for PII synthetic data generators."""


# =============================================================================
# REGEX PII TYPE GENERATORS
# =============================================================================

@pii_generators.register(PIIType.EMAIL)
def _gen_email() -> str:
    return generate_safe_email()


@pii_generators.register(PIIType.PHONE)
def _gen_phone() -> str:
    return generate_safe_phone_us()


@pii_generators.register(PIIType.SSN)
def _gen_ssn() -> str:
    return f"000-00-{random_digits(4)}"


@pii_generators.register(PIIType.CREDIT_CARD)
def _gen_credit_card() -> str:
    return f"4000-0000-0000-{random_digits(4)}"


@pii_generators.register(PIIType.IP_V4)
def _gen_ipv4() -> str:
    return generate_safe_ipv4()


@pii_generators.register(PIIType.IBAN)
def _gen_iban() -> str:
    return "DE00000000000000000000"


# =============================================================================
# NER PII TYPE GENERATORS (for contextual entities)
# =============================================================================

FAKE_NAMES = ["John Smith", "Jane Doe", "Alex Johnson", "Sam Wilson", "Chris Lee"]
FAKE_LOCATIONS = ["Springfield", "Riverside", "Maplewood", "Cedar Falls", "Oak Park"]
FAKE_ORGS = ["Acme Corp", "Example Inc", "Test Company", "Sample LLC", "Demo Org"]


@pii_generators.register(PIIType.PERSON)
def _gen_person() -> str:
    return random_choice(FAKE_NAMES)


@pii_generators.register(PIIType.LOCATION)
def _gen_location() -> str:
    return random_choice(FAKE_LOCATIONS)


@pii_generators.register(PIIType.ORGANIZATION)
def _gen_organization() -> str:
    return random_choice(FAKE_ORGS)


@pii_generators.register(PIIType.ADDRESS)
def _gen_address() -> str:
    return f"{random_int(100, 999)} Main Street, {random_choice(FAKE_LOCATIONS)}"
