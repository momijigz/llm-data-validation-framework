// PII Detection Types

export type AnonymizationMethod = 'redact' | 'hash' | 'mask' | 'substitute';
export type DetectorType = 'regex' | 'ner' | 'abai' | 'cascade_ensemble';
export type DefaultAction = 'anonymize' | 'redact' | 'hash' | 'mask' | 'remove' | 'flag' | 'pass';

// Content Moderation (Toxicity) Types
export type ToxicityPreset = 'lexical_only' | 'nuanced' | 'hatebert' | 'cascade';
export type ToxicityLevel = 'NONE' | 'LOW' | 'MEDIUM' | 'HIGH' | 'SEVERE';
export type ToxicityAnonymizationMethod = 'redact' | 'mask' | 'remove';

// Deduplication Types
export type HashAlgorithm = 'sha256' | 'xxhash';
export type NormalizationMethod = 'none' | 'lowercase' | 'whitespace' | 'full';
export type DeduplicationType = 'exact' | 'fuzzy' | 'semantic' | 'cascade';
export type TokenizationMethod = 'words' | 'ngrams' | 'shingles';
export type FuzzyPreset = 'fast' | 'accurate' | 'strict';
export type SimilarityMetric = 'cosine' | 'euclidean' | 'dot_product';
export type SemanticPreset = 'fast' | 'accurate' | 'strict' | 'multilingual';
export type DeduplicationPreset = 'exact' | 'fuzzy' | 'semantic' | 'cascade' | null;

export interface FuzzyConfig {
  num_perm: number;           // Number of permutations (16-256)
  threshold: number;          // Similarity threshold (0.0-1.0)
  tokenization: TokenizationMethod;
  ngram_size: number;         // N-gram size for ngrams/shingles tokenization
}

export interface SemanticConfig {
  model_name: string;         // Sentence-BERT model name
  threshold: number;          // Cosine similarity threshold (0.0-1.0)
  similarity_metric: SimilarityMetric;
  use_gpu: boolean;           // Use GPU for embeddings
  embedding_batch_size: number; // Batch size for embedding computation
}

export type CascadeMode = 'fast' | 'balanced' | 'thorough';

export interface DeduplicationCascadeConfig {
  mode: CascadeMode;
  exact_enabled: boolean;
  fuzzy_enabled: boolean;
  semantic_enabled: boolean;
  skip_fuzzy_if_exact_clean: boolean;
  skip_semantic_if_fuzzy_confident: boolean;
  fuzzy_confidence_threshold: number;
}

export interface DeduplicationConfig {
  enabled: boolean;
  dedup_type: DeduplicationType;
  dedup_preset: DeduplicationPreset;
  // Exact deduplication settings
  hash_algorithm: HashAlgorithm;
  // Fuzzy deduplication settings
  fuzzy: FuzzyConfig;
  // Semantic deduplication settings
  semantic: SemanticConfig;
  // Cascade settings
  cascade: DeduplicationCascadeConfig;
  // Shared settings
  normalization: NormalizationMethod;
  case_sensitive: boolean;
  ignore_whitespace: boolean;
}

// Cascade early exit configuration for toxicity
export interface CascadeConfig {
  enabled: boolean;
  skip_detoxify_if_clean: boolean;
  skip_hatebert_if_confident: boolean;
  detoxify_confidence_threshold: number;
  text_length_threshold: number;
  always_run_hatebert_for_hate_speech: boolean;
}

// Cascade early exit configuration for PII
export interface PIICascadeConfig {
  enabled: boolean;
  early_exit: boolean;  // Enable early exit optimization
  spacy_confidence_threshold: number;
}

export type DeviceType = 'cpu' | 'cuda';

export interface ToxicityConfig {
  enabled: boolean;
  preset: ToxicityPreset;
  anonymization_method: ToxicityAnonymizationMethod;
  device: DeviceType;
  cascade: CascadeConfig;
}

export interface ToxicSpan {
  text: string;
  toxicity_type: string;
  start: number;
  end: number;
  confidence: number;
  level: ToxicityLevel;
  category?: string;
}

export interface ToxicityResult {
  is_toxic: boolean;
  level: ToxicityLevel;
  confidence: number;
  spans: ToxicSpan[];
  stages_run?: number[];  // [1], [1,2], or [1,2,3] indicating which cascade stages executed
}

// Deduplication result for a single record
export interface DeduplicationRecordResult {
  is_duplicate: boolean;
  duplicate_of?: string;        // ID of the original record this is a duplicate of
}

// Duplicate group showing all records with same content
export interface DuplicateGroup {
  group_id: string;
  original_id: string;          // The first/kept record ID
  original_text: string;        // The text content
  duplicate_ids: string[];      // IDs of duplicate records
  count: number;                // Total records in group
}

export const PII_TYPES = [
  'EMAIL',
  'PHONE',
  'SSN',
  'CREDIT_CARD',
  'IBAN',
  'IP_V4',
  'IP_V6',
  'MAC_ADDRESS',
  'PASSPORT',
  'DATE_OF_BIRTH',
  'VIN',
  'PERSON',
  'LOCATION',
  'ORGANIZATION',
  'DATE_CONTEXTUAL',
  'ADDRESS',
] as const;

export type PIIType = typeof PII_TYPES[number];

export interface AnonymizationConfig {
  enabled: boolean;
  default_method: AnonymizationMethod;
  hash_algorithm: string;
  hash_salt: string | null;
  mask_char: string;
  mask_visible_chars: number;
  mask_position: string;
  redact_format: string;
}

export interface ChecksumConfig {
  enabled: boolean;
  luhn_check: boolean;
  iban_check: boolean;
  validation_pass_boost: number;
  validation_fail_penalty: number;
}

export interface ActionPolicy {
  default_action: DefaultAction;
  high_risk_types: PIIType[];
  high_risk_action: string;
  removal_threshold: number;
  confidence_threshold: number;
}

export interface PIIConfig {
  detector_type: DetectorType;
  name: string;
  min_confidence: number;
  enabled_types: PIIType[] | null;
  anonymization: AnonymizationConfig;
  checksums: ChecksumConfig;
  action_policy: ActionPolicy;
  cascade: PIICascadeConfig;
  preset: string | null;
  // PII Detection toggle
  pii_enabled: boolean;
  // Content moderation
  toxicity: ToxicityConfig;
  // Deduplication
  deduplication: DeduplicationConfig;
}

export interface PIIEntity {
  text: string;
  pii_type: string;
  start: number;
  end: number;
  confidence: number;
  detector: string;
  context: string;
  validated: boolean;
}

export interface RecordResult {
  id: string;
  original_text: string;
  action: string;  // Overall combined action (most restrictive of pii_action + toxic_action)
  pii_action?: string;  // Independent PII action: pass, anonymize, remove, flag
  toxic_action?: string;  // Independent toxicity action: pass, anonymize, remove
  dedup_status: string;  // unique, duplicate
  deduplication?: DeduplicationRecordResult;
  // Stage 2 fields - only populated for non-duplicate records
  cleaned_text?: string;  // Combined: both PII + toxicity applied
  pii_cleaned_text?: string;  // Only PII anonymization applied
  toxic_cleaned_text?: string;  // Only toxicity anonymization applied
  pii_status?: string;  // clean, flagged, detected
  toxic_status?: string;  // clean, detected
  pii_entities?: PIIEntity[];
  pii_count?: number;
  toxicity?: ToxicityResult;
  duplicate_group_id?: string;  // Hash or group identifier
  occurrence_count?: number;    // How many times this content appears
  similarity_score?: number;    // For fuzzy/semantic deduplication (0.0-1.0)
}

export interface ProcessingStats {
  records_processed: number;
  records_clean: number;
  records_anonymized: number;
  records_removed: number;
  records_flagged: number;
  records_error: number;
  pii_detected: number;
  pii_by_type: Record<string, number>;
  // Toxicity stats
  records_with_toxicity?: number;
  toxicity_by_level?: Record<string, number>;
  // Deduplication stats
  records_deduplicated?: number;
  duplicate_groups?: number;
  dedup_method?: string;
}

export interface ProcessingResponse {
  success: boolean;
  message: string;
  stats: ProcessingStats;
  results: RecordResult[];
  config_used: Record<string, unknown>;
  duplicate_groups?: DuplicateGroup[];  // Groups of duplicate records for Stage 1 display
}

export interface ProcessingProgress {
  processed: number;
  total: number;
  stage?: 'deduplication' | 'pii_toxicity';
}

export type LogLevel = 'info' | 'success' | 'warn' | 'error';

export interface LogEntry {
  level: LogLevel;
  message: string;
  timestamp: number;
}

// Chart data types for summary dashboard
export interface PIITypeChartData {
  type: string;
  count: number;
  percentage: number;
}

export interface ActionChartData {
  action: string;
  count: number;
  percentage: number;
  color: string;
}

export interface ConfidenceDistributionData {
  range: string;
  count: number;
}

export const DEFAULT_PII_CASCADE_CONFIG: PIICascadeConfig = {
  enabled: true,
  early_exit: true,
  spacy_confidence_threshold: 0.85,
};

export const DEFAULT_CONFIG: PIIConfig = {
  detector_type: 'cascade_ensemble',
  name: 'api_config',
  min_confidence: 0.5,
  enabled_types: null,
  pii_enabled: true,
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
    confidence_threshold: 0.7,
  },
  cascade: DEFAULT_PII_CASCADE_CONFIG,
  preset: null,
  toxicity: {
    enabled: false,
    preset: 'lexical_only',
    anonymization_method: 'redact',
    device: 'cpu',
    cascade: {
      enabled: true,
      skip_detoxify_if_clean: true,
      skip_hatebert_if_confident: true,
      detoxify_confidence_threshold: 0.85,
      text_length_threshold: 5000,
      always_run_hatebert_for_hate_speech: true,
    },
  },
  deduplication: {
    enabled: true,
    dedup_type: 'exact',
    dedup_preset: 'exact',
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
      embedding_batch_size: 32,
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
};

export const DEFAULT_TOXICITY_CONFIG: ToxicityConfig = {
  enabled: false,
  preset: 'lexical_only',
  anonymization_method: 'redact',
  device: 'cpu',
  cascade: {
    enabled: true,
    skip_detoxify_if_clean: true,
    skip_hatebert_if_confident: true,
    detoxify_confidence_threshold: 0.85,
    text_length_threshold: 5000,
    always_run_hatebert_for_hate_speech: true,
  },
};
