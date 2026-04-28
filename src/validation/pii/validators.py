"""Checksum validators for PII verification."""

import re
from typing import Tuple

from .enums import PIIType
from .config import ChecksumConfig


class PIIValidators:
    """
    Checksum validators for PII types.
    
    Validates detected PII using known algorithms:
        - Credit Card: Luhn algorithm (ISO/IEC 7812-1)
        - IBAN: mod-97 algorithm (ISO 13616)
    
    Usage:
        validators = PIIValidators(config.checksums)
        is_valid, adjusted_confidence = validators.validate(entity)
    """
    
    def __init__(self, config: ChecksumConfig):
        """
        Initialize validators.
        
        Args:
            config: Checksum validation settings
        """
        self.config = config
        self._stats = {
            'validations_run': 0,
            'validations_passed': 0,
            'validations_failed': 0,
        }
    
    def validate(
        self, 
        text: str, 
        pii_type: PIIType, 
        base_confidence: float
    ) -> Tuple[bool, float]:
        """
        Validate PII and adjust confidence.
        
        Args:
            text: The detected PII text
            pii_type: Type of PII
            base_confidence: Starting confidence score
            
        Returns:
            Tuple of (is_valid, adjusted_confidence)
        """
        if not self.config.enabled:
            return True, base_confidence
        
        # Get validator for this type
        validator = self._get_validator(pii_type)
        
        if validator is None:
            # No validator for this type
            return True, base_confidence
        
        # Run validation
        self._stats['validations_run'] += 1
        is_valid = validator(text)
        
        # Adjust confidence
        if is_valid:
            self._stats['validations_passed'] += 1
            adjusted = base_confidence + self.config.validation_pass_boost
        else:
            self._stats['validations_failed'] += 1
            adjusted = base_confidence - self.config.validation_fail_penalty
        
        # Clamp to valid range
        adjusted = max(0.1, min(1.0, adjusted))
        
        return is_valid, adjusted
    
    def _get_validator(self, pii_type: PIIType):
        """Get validator function for PII type."""
        validators = {
            PIIType.CREDIT_CARD: self._luhn_check if self.config.luhn_check else None,
            PIIType.IBAN: self._iban_check if self.config.iban_check else None,
        }
        return validators.get(pii_type)
    
    def _luhn_check(self, number: str) -> bool:
        """
        Luhn algorithm for credit card validation.
        
        ISO/IEC 7812-1 standard checksum used by:
            - Credit cards (Visa, MasterCard, Amex, etc.)
            - IMEI numbers
            - Various ID numbers
        
        Algorithm:
            1. From right, double every second digit
            2. If doubled digit > 9, subtract 9
            3. Sum all digits
            4. Valid if sum % 10 == 0
        
        Args:
            number: Credit card number (may contain separators)
            
        Returns:
            True if valid checksum
        """
        # Remove non-digits
        digits = [int(d) for d in re.sub(r'\D', '', number)]
        
        if len(digits) < 13 or len(digits) > 19:
            return False
        
        # Double every second digit from right
        for i in range(len(digits) - 2, -1, -2):
            digits[i] *= 2
            if digits[i] > 9:
                digits[i] -= 9
        
        return sum(digits) % 10 == 0
    
    def _iban_check(self, iban: str) -> bool:
        """
        IBAN validation using mod-97 algorithm.
        
        ISO 13616 standard for International Bank Account Numbers.
        
        Algorithm:
            1. Move first 4 chars to end
            2. Convert letters to numbers (A=10, B=11, ..., Z=35)
            3. Valid if number % 97 == 1
        
        Args:
            iban: IBAN string (may contain spaces/dashes)
            
        Returns:
            True if valid checksum
        """
        # Remove separators and uppercase
        clean = re.sub(r'[\s-]', '', iban).upper()
        
        # Check length (15-34 characters)
        if len(clean) < 15 or len(clean) > 34:
            return False
        
        # Check format: 2 letters + 2 digits + alphanumeric
        if not re.match(r'^[A-Z]{2}\d{2}[A-Z0-9]+$', clean):
            return False
        
        # Move first 4 chars to end
        rearranged = clean[4:] + clean[:4]
        
        # Convert letters to numbers
        numeric = ''
        for char in rearranged:
            if char.isalpha():
                numeric += str(ord(char) - 55)  # A=10, B=11, etc.
            else:
                numeric += char
        
        # Mod 97 check
        return int(numeric) % 97 == 1
    
    def get_stats(self) -> dict:
        """Get validation statistics."""
        return self._stats.copy()
    
    def reset_stats(self) -> None:
        """Reset statistics."""
        self._stats = {
            'validations_run': 0,
            'validations_passed': 0,
            'validations_failed': 0,
        }

