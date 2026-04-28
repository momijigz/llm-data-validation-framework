/**
 * Preset configurations matching backend PIIDetectorConfig presets.
 * These define the exact settings for each compliance/detection mode.
 */

import { PIIConfig, PIIType, DEFAULT_CONFIG, DEFAULT_TOXICITY_CONFIG, DEFAULT_PII_CASCADE_CONFIG, DeduplicationConfig, DeduplicationPreset } from '../types';

// Region-specific PII types for compliance presets
export const EU_PII_TYPES: PIIType[] = [
  'EMAIL',
  'PHONE',
  'IBAN',
  'CREDIT_CARD',
  'IP_V4',
  'IP_V6',
  'PASSPORT',
  'DATE_OF_BIRTH',
  'MAC_ADDRESS',
];

export const US_PII_TYPES: PIIType[] = [
  'EMAIL',
  'PHONE',
  'SSN',
  'CREDIT_CARD',
  'IP_V4',
  'IP_V6',
  'PASSPORT',
  'DATE_OF_BIRTH',
  'VIN',
];

export const HIPAA_PII_TYPES: PIIType[] = [
  'PERSON',
  'EMAIL',
  'PHONE',
  'SSN',
  'DATE_OF_BIRTH',
  'IP_V4',
  'IP_V6',
];

export interface PresetDefinition {
  id: string;
  name: string;
  description: string;
  config: Partial<PIIConfig>;
}

export interface ToxicityPresetDefinition {
  id: string;
  name: string;
  description: string;
  preset: 'lexical_only' | 'nuanced' | 'hatebert' | 'cascade';
  cascade: {
    enabled: boolean;
    skip_detoxify_if_clean: boolean;
    skip_hatebert_if_confident: boolean;
    detoxify_confidence_threshold: number;
    text_length_threshold: number;
    always_run_hatebert_for_hate_speech: boolean;
  };
}

export const PRESET_CONFIGS: Record<string, PresetDefinition> = {
  gdpr: {
    id: 'gdpr',
    name: 'GDPR',
    description: 'EU GDPR compliance with hash anonymization (pseudonymization)',
    config: {
      detector_type: 'cascade_ensemble',
      min_confidence: 0.7,
      enabled_types: [...EU_PII_TYPES, 'PERSON'],
      anonymization: {
        enabled: true,
        default_method: 'hash',
        hash_algorithm: 'sha256',
        hash_salt: 'gdpr-salt',
        mask_char: '*',
        mask_visible_chars: 4,
        mask_position: 'end',
        redact_format: '[{type}_REDACTED]',
      },
      checksums: {
        enabled: true,
        luhn_check: true,
        iban_check: true,
        validation_pass_boost: 0.10,
        validation_fail_penalty: 0.25,
      },
      action_policy: {
        default_action: 'anonymize',
        high_risk_types: ['SSN', 'CREDIT_CARD', 'PASSPORT'],
        high_risk_action: 'anonymize',
        removal_threshold: 10,
        confidence_threshold: 0.7,
      },
    },
  },
  ccpa: {
    id: 'ccpa',
    name: 'CCPA',
    description: 'California CCPA compliance with redaction',
    config: {
      detector_type: 'cascade_ensemble',
      min_confidence: 0.6,
      enabled_types: [...US_PII_TYPES, 'PERSON'],
      anonymization: {
        enabled: true,
        default_method: 'redact',
        hash_algorithm: 'sha256',
        hash_salt: null,
        mask_char: '*',
        mask_visible_chars: 4,
        mask_position: 'end',
        redact_format: '[{type}_REDACTED]',
      },
      checksums: {
        enabled: true,
        luhn_check: true,
        iban_check: true,
        validation_pass_boost: 0.10,
        validation_fail_penalty: 0.25,
      },
      action_policy: {
        default_action: 'anonymize',
        high_risk_types: ['SSN', 'CREDIT_CARD', 'PASSPORT'],
        high_risk_action: 'anonymize',
        removal_threshold: 10,
        confidence_threshold: 0.6,
      },
    },
  },
  hipaa: {
    id: 'hipaa',
    name: 'HIPAA',
    description: 'US Healthcare PHI protection with strict privacy controls',
    config: {
      detector_type: 'cascade_ensemble',
      min_confidence: 0.8,
      enabled_types: HIPAA_PII_TYPES,
      anonymization: {
        enabled: true,
        default_method: 'hash',
        hash_algorithm: 'sha256',
        hash_salt: 'hipaa-salt',
        mask_char: '*',
        mask_visible_chars: 0,
        mask_position: 'end',
        redact_format: '[{type}_REDACTED]',
      },
      checksums: {
        enabled: true,
        luhn_check: true,
        iban_check: true,
        validation_pass_boost: 0.10,
        validation_fail_penalty: 0.25,
      },
      action_policy: {
        default_action: 'anonymize',
        high_risk_types: ['SSN', 'CREDIT_CARD', 'PASSPORT'],
        high_risk_action: 'remove',
        removal_threshold: 5,
        confidence_threshold: 0.8,
      },
    },
  },
};

/**
 * Get a complete PIIConfig for a preset by merging with defaults.
 */
export function getPresetConfig(presetId: string): PIIConfig | null {
  const preset = PRESET_CONFIGS[presetId];
  if (!preset) return null;

  // Deep merge preset config with defaults
  return {
    ...DEFAULT_CONFIG,
    ...preset.config,
    anonymization: {
      ...DEFAULT_CONFIG.anonymization,
      ...preset.config.anonymization,
    },
    checksums: {
      ...DEFAULT_CONFIG.checksums,
      ...preset.config.checksums,
    },
    action_policy: {
      ...DEFAULT_CONFIG.action_policy,
      ...preset.config.action_policy,
    },
    cascade: {
      ...DEFAULT_PII_CASCADE_CONFIG,
      ...(preset.config.cascade || {}),
    },
    toxicity: {
      ...DEFAULT_TOXICITY_CONFIG,
      ...preset.config.toxicity,
      cascade: {
        ...DEFAULT_TOXICITY_CONFIG.cascade,
        ...(preset.config.toxicity?.cascade || {}),
      },
    },
    deduplication: {
      ...DEFAULT_CONFIG.deduplication,
      ...preset.config.deduplication,
      dedup_preset: preset.config.deduplication?.dedup_preset ?? null,
      fuzzy: {
        ...DEFAULT_CONFIG.deduplication.fuzzy,
        ...(preset.config.deduplication?.fuzzy || {}),
      },
      semantic: {
        ...DEFAULT_CONFIG.deduplication.semantic,
        ...(preset.config.deduplication?.semantic || {}),
      },
      cascade: {
        ...DEFAULT_CONFIG.deduplication.cascade,
        ...(preset.config.deduplication?.cascade || {}),
      },
    },
    pii_enabled: preset.config.pii_enabled ?? DEFAULT_CONFIG.pii_enabled,
    preset: presetId,
  } as PIIConfig;
}

/**
 * Get all preset definitions for display in UI.
 */
export function getAllPresets(): PresetDefinition[] {
  return Object.values(PRESET_CONFIGS);
}

/**
 * Toxicity detection presets with cascade early exit configuration.
 */
export const TOXICITY_PRESET_CONFIGS: Record<string, ToxicityPresetDefinition> = {
  lexical_only: {
    id: 'lexical_only',
    name: 'Lexical Only',
    description: 'Fast wordlist-based detection for profanity and explicit content',
    preset: 'lexical_only',
    cascade: {
      enabled: false,
      skip_detoxify_if_clean: false,
      skip_hatebert_if_confident: false,
      detoxify_confidence_threshold: 0.85,
      text_length_threshold: 5000,
      always_run_hatebert_for_hate_speech: false,
    },
  },
  nuanced: {
    id: 'nuanced',
    name: 'Nuanced',
    description: 'Lexical + Detoxify ML for multi-dimensional toxicity scoring',
    preset: 'nuanced',
    cascade: {
      enabled: true,
      skip_detoxify_if_clean: true,
      skip_hatebert_if_confident: false,
      detoxify_confidence_threshold: 0.85,
      text_length_threshold: 5000,
      always_run_hatebert_for_hate_speech: false,
    },
  },
  hatebert: {
    id: 'hatebert',
    name: 'Toxic-BERT',
    description: 'Deep toxicity detection with the unitary/toxic-bert transformer (6-label multi-label head)',
    preset: 'hatebert',
    cascade: {
      enabled: true,
      skip_detoxify_if_clean: true,
      skip_hatebert_if_confident: true,
      detoxify_confidence_threshold: 0.85,
      text_length_threshold: 5000,
      always_run_hatebert_for_hate_speech: true,
    },
  },
  cascade: {
    id: 'cascade',
    name: 'Cascade',
    description: 'Full 3-stage pipeline with early exit optimization for best accuracy/speed balance',
    preset: 'cascade',
    cascade: {
      enabled: true,
      skip_detoxify_if_clean: true,
      skip_hatebert_if_confident: true,
      detoxify_confidence_threshold: 0.85,
      text_length_threshold: 5000,
      always_run_hatebert_for_hate_speech: true,
    },
  },
};

/**
 * Get all toxicity preset definitions for display in UI.
 */
export function getAllToxicityPresets(): ToxicityPresetDefinition[] {
  return Object.values(TOXICITY_PRESET_CONFIGS);
}

/**
 * Deduplication preset definitions for Quick Presets UI.
 */
export interface DeduplicationPresetDefinition {
  id: DeduplicationPreset;
  name: string;
  description: string;
  config: Partial<DeduplicationConfig>;
}

export const DEDUPLICATION_PRESET_CONFIGS: Record<string, DeduplicationPresetDefinition> = {
  exact: {
    id: 'exact',
    name: 'Exact',
    description: 'Fast hash-based identical match detection',
    config: {
      dedup_type: 'exact',
      hash_algorithm: 'xxhash',
      normalization: 'full',
      case_sensitive: false,
      ignore_whitespace: true,
    },
  },
  fuzzy: {
    id: 'fuzzy',
    name: 'Fuzzy',
    description: 'Near-duplicate detection with character n-grams',
    config: {
      dedup_type: 'fuzzy',
      fuzzy: {
        num_perm: 128,
        threshold: 0.8,
        tokenization: 'ngrams',
        ngram_size: 3,
      },
      normalization: 'full',
      case_sensitive: false,
      ignore_whitespace: true,
    },
  },
  semantic: {
    id: 'semantic',
    name: 'Semantic',
    description: 'Meaning-based duplicate detection using embeddings',
    config: {
      dedup_type: 'semantic',
      semantic: {
        model_name: 'paraphrase-MiniLM-L6-v2',
        threshold: 0.55,
        similarity_metric: 'cosine',
        use_gpu: true,
        embedding_batch_size: 64,
      },
      normalization: 'full',
      case_sensitive: false,
      ignore_whitespace: true,
    },
  },
  cascade: {
    id: 'cascade',
    name: 'Cascade',
    description: 'Exact → Fuzzy → Semantic with gating',
    config: {
      dedup_type: 'cascade',
      hash_algorithm: 'xxhash',
      fuzzy: {
        num_perm: 128,
        threshold: 0.8,
        tokenization: 'ngrams',
        ngram_size: 3,
      },
      semantic: {
        model_name: 'paraphrase-MiniLM-L6-v2',
        threshold: 0.55,
        similarity_metric: 'cosine',
        use_gpu: true,
        embedding_batch_size: 64,
      },
      cascade: {
        mode: 'balanced',
        exact_enabled: true,
        fuzzy_enabled: true,
        semantic_enabled: true,
        skip_fuzzy_if_exact_clean: false,
        skip_semantic_if_fuzzy_confident: true,
        fuzzy_confidence_threshold: 0.75,
      },
      normalization: 'full',
      case_sensitive: false,
      ignore_whitespace: true,
    },
  },
};

/**
 * Get a complete DeduplicationConfig for a preset by merging with defaults.
 */
export function getDeduplicationPresetConfig(presetId: string): DeduplicationConfig | null {
  const preset = DEDUPLICATION_PRESET_CONFIGS[presetId];
  if (!preset) return null;

  return {
    ...DEFAULT_CONFIG.deduplication,
    ...preset.config,
    fuzzy: {
      ...DEFAULT_CONFIG.deduplication.fuzzy,
      ...(preset.config.fuzzy || {}),
    },
    semantic: {
      ...DEFAULT_CONFIG.deduplication.semantic,
      ...(preset.config.semantic || {}),
    },
    cascade: {
      ...DEFAULT_CONFIG.deduplication.cascade,
      ...(preset.config.cascade || {}),
    },
    dedup_preset: preset.id,
  };
}

/**
 * Get all deduplication preset definitions for display in UI.
 */
export function getAllDeduplicationPresets(): DeduplicationPresetDefinition[] {
  return Object.values(DEDUPLICATION_PRESET_CONFIGS);
}
