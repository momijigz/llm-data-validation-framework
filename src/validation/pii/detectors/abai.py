"""Ab-AI PII Model detector for high-accuracy PII detection."""

import os
import logging
from typing import List, Dict, Optional

from validation.pii.config import PIIDetectorConfig
from validation.pii.models import PIIEntity
from validation.pii.enums import PIIType
from .base import BasePIIDetector

logger = logging.getLogger(__name__)


class AbAIPIIDetector(BasePIIDetector):
    """
    Ab-AI PII Model detector using ab-ai/pii_model from Hugging Face.

    This detector uses a specialized BERT-based model fine-tuned for PII detection (URL: https://huggingface.co/ab-ai/pii_model)
    with high accuracy (96% F1 score) across 32 PII entity types.

    """

    # Mapping from ab-ai model labels to our PIIType enum
    LABEL_MAPPING = {
        # Personal Info
        "FIRSTNAME": PIIType.PERSON,
        "LASTNAME": PIIType.PERSON,
        "MIDDLENAME": PIIType.PERSON,
        "DOB": PIIType.DATE_OF_BIRTH,
        "AGE": PIIType.PERSON,
        "GENDER": PIIType.PERSON,
        "SEX": PIIType.PERSON,
        "PREFIX": PIIType.PERSON,

        # Contact Info
        "EMAIL": PIIType.EMAIL,
        "PHONENUMBER": PIIType.PHONE,
        "USERNAME": PIIType.PERSON,
        "PASSWORD": PIIType.PERSON,  # No specific type, use PERSON
        "URL": PIIType.PERSON,  # No specific type

        # Financial
        "CREDITCARDNUMBER": PIIType.CREDIT_CARD,
        "CREDITCARDCVV": PIIType.CREDIT_CARD,
        "CREDITCARDISSUER": PIIType.ORGANIZATION,
        "ACCOUNTNUMBER": PIIType.CREDIT_CARD,  # Close enough
        "ACCOUNTNAME": PIIType.PERSON,
        "AMOUNT": PIIType.PERSON,  # No specific type
        "IBAN": PIIType.IBAN,

        # Address
        "STREET": PIIType.ADDRESS,
        "BUILDINGNUMBER": PIIType.ADDRESS,
        "CITY": PIIType.LOCATION,
        "STATE": PIIType.LOCATION,
        "COUNTY": PIIType.LOCATION,
        "ZIPCODE": PIIType.ADDRESS,
        "SECONDARYADDRESS": PIIType.ADDRESS,

        # Other
        "COMPANYNAME": PIIType.ORGANIZATION,
        "SSN": PIIType.SSN,
        "PIN": PIIType.PERSON,  # No specific type
        "DATE": PIIType.DATE_CONTEXTUAL,
    }

    def __init__(self, config: PIIDetectorConfig = None):
        """
        Initialize Ab-AI PII detector.

        Args:
            config: Detector configuration

        Raises:
            ImportError: If transformers/torch not installed
            OSError: If model can't be loaded or authentication fails
        """
        super().__init__(config)

        self._model = None
        self._tokenizer = None
        self._load_model()

        logger.info("AbAIPIIDetector initialized successfully")

    def _load_model(self) -> None:
        """Load ab-ai/pii_model from Hugging Face."""
        try:
            from transformers import pipeline
            from huggingface_hub import login
        except ImportError:
            raise ImportError(
                "Required packages not installed. Run: "
                "pip install transformers torch huggingface-hub"
            )

        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        # Authenticate with Hugging Face
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            try:
                login(token=hf_token)
                logger.info("Authenticated with Hugging Face using HF_TOKEN")
            except Exception as e:
                logger.warning(f"HF authentication failed: {e}")
        else:
            logger.warning(
                "HF_TOKEN not found in environment. "
                "Model may fail to load if not previously authenticated. "
                "Run: huggingface-cli login"
            )

        # Load the model pipeline
        try:
            logger.info("Loading ab-ai/pii_model (this may take a moment)...")
            self._model = pipeline(
                "token-classification",
                model="ab-ai/pii_model",
                aggregation_strategy="simple",  # Merge subword tokens
            )
            logger.info("ab-ai/pii_model loaded successfully")
        except OSError as e:
            raise OSError(
                f"Failed to load ab-ai/pii_model: {e}\n"
                "This model requires authentication. Please:\n"
                "1. Set HF_TOKEN environment variable, OR\n"
                "2. Run: huggingface-cli login\n"
                "Get token from: https://huggingface.co/settings/tokens"
            )

    def detect(self, text: str) -> List[PIIEntity]:
        """
        Detect PII using ab-ai/pii_model.

        Args:
            text: Input text to scan

        Returns:
            List of detected PIIEntity objects
        """
        if not text or not isinstance(text, str):
            return []

        self._stats['texts_processed'] += 1

        # Run the model
        try:
            results = self._model(text)
        except Exception as e:
            logger.error(f"Error running ab-ai model: {e}")
            return []

        # Convert results to PIIEntity objects
        entities = []
        for result in results:
            # result = {
            #     'entity_group': 'EMAIL',
            #     'score': 0.99,
            #     'word': 'john@example.com',
            #     'start': 13,
            #     'end': 31
            # }

            entity_label = result.get('entity_group', '')
            confidence = result.get('score', 0.0)
            word = result.get('word', '')
            start = result.get('start', 0)
            end = result.get('end', 0)

            # Map label to PIIType
            pii_type = self._map_label_to_type(entity_label)
            if pii_type is None:
                logger.debug(f"Unmapped entity type: {entity_label}")
                continue

            # Filter by enabled types
            if pii_type not in self.config.enabled_types:
                continue

            # Filter by confidence
            if confidence < self.config.min_confidence:
                continue

            # Create entity
            entity = PIIEntity(
                text=word,
                pii_type=pii_type,
                start=start,
                end=end,
                confidence=float(confidence),
                detector="abai",
                validated=False,
            )

            entities.append(entity)

            # Update stats
            self._stats['entities_detected'] += 1
            type_name = pii_type.value
            if type_name not in self._stats['by_type']:
                self._stats['by_type'][type_name] = 0
            self._stats['by_type'][type_name] += 1

        return entities

    def _map_label_to_type(self, label: str) -> Optional[PIIType]:
        """
        Map ab-ai model label to PIIType.

        Args:
            label: Entity label from ab-ai model

        Returns:
            Corresponding PIIType or None if unmapped
        """
        # Remove B- and I- prefixes if present
        clean_label = label.replace('B-', '').replace('I-', '')
        return self.LABEL_MAPPING.get(clean_label)

    def get_model_info(self) -> Dict[str, any]:
        """Get information about the loaded model."""
        return {
            "detector": "abai",
            "model": "ab-ai/pii_model",
            "url": "https://huggingface.co/ab-ai/pii_model",
            "base_model": "bert-base-cased",
            "f1_score": 0.9606,
            "recall": 0.9660,
            "precision": 0.9553,
            "supported_entities": len(self.LABEL_MAPPING),
            "entity_types": list(self.LABEL_MAPPING.keys()),
        }
