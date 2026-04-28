import { useState } from 'react';
import {
  PIIConfig,
  PII_TYPES,
  AnonymizationMethod,
  DetectorType,
  ToxicityPreset,
  ToxicityAnonymizationMethod,
  HashAlgorithm,
  NormalizationMethod,
  DeduplicationType,
  FuzzyConfig,
  TokenizationMethod,
  SemanticConfig,
  SimilarityMetric,
  DeduplicationCascadeConfig,
  CascadeMode,
  PIICascadeConfig,
} from '../types';
import { PRESET_CONFIGS, getPresetConfig, DEDUPLICATION_PRESET_CONFIGS, getDeduplicationPresetConfig } from '../config/presets';

export interface ConfigFormProps {
  config: PIIConfig;
  onChange: (config: PIIConfig) => void;
  stage?: 'all' | 'deduplication' | 'pii_toxicity';  // Which sections to render
  disabled?: boolean;  // Disable all controls (used when stage is complete)
}

// Build presets array from PRESET_CONFIGS with Custom option first
const PRESETS = [
  { id: null, name: 'Custom', description: 'Customize all settings manually' },
  ...Object.values(PRESET_CONFIGS).map((p) => ({
    id: p.id,
    name: p.name,
    description: p.description,
  })),
];

const DETECTOR_TYPES: { value: DetectorType; label: string; description: string }[] = [
  { value: 'regex', label: 'Regex (Fast)', description: 'Pattern matching - Email, SSN, Credit Card, Phone, IP, etc.' },
  { value: 'ner', label: 'NER (spaCy)', description: 'Named entities - Person, Location, Organization. Requires: spaCy' },
  { value: 'abai', label: 'Ab-AI (BERT)', description: 'High-accuracy ML model (96% F1). Requires: HuggingFace token' },
  { value: 'cascade_ensemble', label: 'Cascade Ensemble', description: 'Staged pipeline combining Regex + NER + Ab-AI with early-exit optimization' },
];

const ANONYMIZATION_METHODS: { value: AnonymizationMethod; label: string; description?: string }[] = [
  { value: 'redact', label: 'Redact [TYPE_REDACTED]', description: 'Replace with type placeholder' },
  { value: 'hash', label: 'Hash (SHA-256)', description: 'Replace with truncated hash' },
  { value: 'mask', label: 'Mask (****1234)', description: 'Partially mask the value' },
  { value: 'substitute', label: 'Substitute', description: 'Replace with synthetic data' },
];

const TOXICITY_PRESETS: { value: ToxicityPreset; label: string; description: string }[] = [
  { value: 'lexical_only', label: 'Lexical Only', description: 'Fast wordlist matching. No ML models required.' },
  { value: 'nuanced', label: 'Nuanced', description: 'Lexical + Detoxify ML. Multi-dimensional toxicity scoring.' },
  { value: 'hatebert', label: 'Toxic-BERT', description: 'Deep toxicity detection using the unitary/toxic-bert transformer (6-label multi-label head).' },
  { value: 'cascade', label: 'Cascade', description: 'Full 3-stage pipeline with early exit. Best accuracy/speed balance.' },
];

const SANITIZATION_METHODS: { value: ToxicityAnonymizationMethod; label: string; description: string; availableFor: ToxicityPreset[] }[] = [
  { value: 'redact', label: 'Redact', description: 'Replace toxic content with [REDACTED]', availableFor: ['lexical_only', 'nuanced', 'hatebert', 'cascade'] },
  { value: 'mask', label: 'Mask', description: 'Replace toxic content with asterisks (****)', availableFor: ['lexical_only', 'cascade'] },
  { value: 'remove', label: 'Remove', description: 'Remove toxic content entirely', availableFor: ['lexical_only', 'nuanced', 'hatebert', 'cascade'] },
];

const HASH_ALGORITHMS: { value: HashAlgorithm; label: string; description: string }[] = [
  { value: 'sha256', label: 'SHA-256', description: 'Cryptographic hash, ~500MB/s. Good balance of speed and security.' },
  { value: 'xxhash', label: 'xxHash', description: 'Non-cryptographic, ~10GB/s. Fastest option for large datasets.' },
];

const NORMALIZATION_METHODS: { value: NormalizationMethod; label: string; description: string }[] = [
  { value: 'full', label: 'Full', description: 'Lowercase + normalize whitespace + strip. Catches most duplicates.' },
  { value: 'lowercase', label: 'Lowercase Only', description: 'Convert to lowercase only.' },
  { value: 'whitespace', label: 'Whitespace Only', description: 'Normalize whitespace only.' },
  { value: 'none', label: 'None', description: 'No normalization. Exact byte-for-byte matching.' },
];
const TOKENIZATION_METHODS: { value: TokenizationMethod; label: string; description: string }[] = [
  { value: 'words', label: 'Words', description: 'Split on whitespace. Best for natural language text.' },
  { value: 'ngrams', label: 'Character N-grams', description: 'Sliding window of N characters. Good for typo detection.' },
  { value: 'shingles', label: 'Word Shingles', description: 'Sliding window of N words. Balances precision and recall.' },
];

const SIMILARITY_METRICS: { value: SimilarityMetric; label: string; description: string }[] = [
  { value: 'cosine', label: 'Cosine', description: 'Cosine similarity (default). Best for normalized embeddings.' },
  { value: 'euclidean', label: 'Euclidean', description: 'Euclidean distance converted to similarity.' },
  { value: 'dot_product', label: 'Dot Product', description: 'Raw dot product. Use with non-normalized embeddings.' },
];

const SEMANTIC_MODELS: { value: string; label: string; description: string }[] = [
  { value: 'paraphrase-MiniLM-L6-v2', label: 'Paraphrase MiniLM-L6 (Recommended)', description: '384 dim, ~80MB. Best for detecting paraphrases and semantic duplicates.' },
  { value: 'all-MiniLM-L6-v2', label: 'MiniLM-L6 (Fast)', description: '384 dim, ~80MB. General-purpose embeddings.' },
  { value: 'all-mpnet-base-v2', label: 'MPNet Base (Accurate)', description: '768 dim, ~420MB. Higher accuracy, slower.' },
];

const DEDUP_TYPES: { value: DeduplicationType; label: string; description: string }[] = [
  { value: 'exact', label: 'Exact', description: 'Hash-based matching. Fast, finds identical texts only.' },
  { value: 'fuzzy', label: 'Fuzzy (MinHash)', description: 'Similarity-based. Finds near-duplicates with configurable threshold.' },
  { value: 'semantic', label: 'Semantic (SBERT)', description: 'Sentence embeddings. Finds semantically similar texts. Requires: sentence-transformers' },
  { value: 'cascade', label: 'Cascade (All Stages)', description: 'Exact → Fuzzy → Semantic with gating. Most thorough.' },
];

const CASCADE_MODES: {
  value: CascadeMode;
  label: string;
  description: string;
  config: Omit<DeduplicationCascadeConfig, 'mode'>;
  fuzzy: FuzzyConfig;
  semantic: { model_name: string; threshold: number; embedding_batch_size: number };
}[] = [
  {
    value: 'fast',
    label: 'Fast',
    description: 'Exact + Fuzzy only. Catches identical and near-duplicate text quickly.',
    config: {
      exact_enabled: true,
      fuzzy_enabled: true,
      semantic_enabled: false,
      skip_fuzzy_if_exact_clean: false,
      skip_semantic_if_fuzzy_confident: true,
      fuzzy_confidence_threshold: 0.75,
    },
    fuzzy: { num_perm: 64, threshold: 0.7, tokenization: 'ngrams', ngram_size: 3 },
    semantic: { model_name: 'paraphrase-MiniLM-L6-v2', threshold: 0.55, embedding_batch_size: 64 },
  },
  {
    value: 'balanced',
    label: 'Balanced',
    description: 'All 3 stages with smart gating. Skips semantic when fuzzy is confident.',
    config: {
      exact_enabled: true,
      fuzzy_enabled: true,
      semantic_enabled: true,
      skip_fuzzy_if_exact_clean: false,
      skip_semantic_if_fuzzy_confident: true,
      fuzzy_confidence_threshold: 0.75,
    },
    fuzzy: { num_perm: 128, threshold: 0.8, tokenization: 'ngrams', ngram_size: 3 },
    semantic: { model_name: 'paraphrase-MiniLM-L6-v2', threshold: 0.55, embedding_batch_size: 64 },
  },
  {
    value: 'thorough',
    label: 'Thorough',
    description: 'All 3 stages, no skipping. Maximum recall at the cost of speed.',
    config: {
      exact_enabled: true,
      fuzzy_enabled: true,
      semantic_enabled: true,
      skip_fuzzy_if_exact_clean: false,
      skip_semantic_if_fuzzy_confident: false,
      fuzzy_confidence_threshold: 0.75,
    },
    fuzzy: { num_perm: 256, threshold: 0.85, tokenization: 'ngrams', ngram_size: 3 },
    semantic: { model_name: 'paraphrase-MiniLM-L6-v2', threshold: 0.5, embedding_batch_size: 32 },
  },
];

const DEDUP_PRESETS = [
  { id: null as string | null, name: 'Custom', description: 'Customize all settings manually' },
  ...Object.values(DEDUPLICATION_PRESET_CONFIGS).map((p) => ({
    id: p.id as string | null,
    name: p.name,
    description: p.description,
  })),
];

// Default cascade config for safe access
const DEFAULT_CASCADE: PIICascadeConfig = {
  enabled: true,
  early_exit: true,
  spacy_confidence_threshold: 0.85,
};

export default function ConfigForm({ config, onChange, stage = 'all', disabled = false }: ConfigFormProps) {
  // Ensure cascade config exists (for backward compatibility)
  const cascadeConfig = config.cascade || DEFAULT_CASCADE;

  const [expandedSections, setExpandedSections] = useState<Record<string, boolean>>({
    detector: true,
    cascadeSettings: true,  // Expanded by default to show early_exit option
    action: false,
    piiTypes: false,
    toxicityPreset: true,
    toxicitySanitization: false,
    deduplicationSettings: true,
    semanticSettings: true,
  });

  // Check if a preset is active (controls should be disabled)
  const isPresetMode = config.preset !== null;
  const activePreset = config.preset ? PRESET_CONFIGS[config.preset] : null;

  // Check if a deduplication preset is active
  const isDedupPresetMode = config.deduplication.dedup_preset !== null;
  const activeDedupPreset = config.deduplication.dedup_preset ? DEDUPLICATION_PRESET_CONFIGS[config.deduplication.dedup_preset] : null;

  const toggleSection = (section: string) => {
    setExpandedSections((prev) => ({ ...prev, [section]: !prev[section] }));
  };

  const handlePresetChange = (presetId: string | null) => {
    if (presetId) {
      // Load the full preset configuration
      const presetConfig = getPresetConfig(presetId);
      if (presetConfig) {
        // Preserve current deduplication and toxicity settings — PII presets should only affect PII config
        onChange({
          ...presetConfig,
          deduplication: config.deduplication,
          toxicity: config.toxicity,
        });
      }
    } else {
      // Switch to custom mode, keep current values but clear preset
      onChange({ ...config, preset: null });
    }
  };

  const updateConfig = (updates: Partial<PIIConfig>) => {
    onChange({ ...config, ...updates, preset: null });
  };

  const updatePIIEnabled = (enabled: boolean) => {
    onChange({ ...config, pii_enabled: enabled });
  };

  const updateAnonymization = (updates: Partial<PIIConfig['anonymization']>) => {
    const newAnonymization = { ...config.anonymization, ...updates, enabled: true };
    onChange({
      ...config,
      anonymization: newAnonymization,
      action_policy: { ...config.action_policy, default_action: 'anonymize' },
      preset: null,
    });
  };

  const togglePIIType = (type: string) => {
    const currentTypes = config.enabled_types || [...PII_TYPES];
    const newTypes = currentTypes.includes(type as any)
      ? currentTypes.filter((t) => t !== type)
      : [...currentTypes, type as any];
    updateConfig({ enabled_types: newTypes.length > 0 ? newTypes : null });
  };

  const updateToxicity = (updates: Partial<PIIConfig['toxicity']>) => {
    onChange({
      ...config,
      toxicity: { ...config.toxicity, ...updates },
    });
  };

  const updateDeduplication = (updates: Partial<PIIConfig['deduplication']>) => {
    onChange({
      ...config,
      deduplication: { ...config.deduplication, ...updates, dedup_preset: null },
    });
  };

  const handleDedupPresetChange = (presetId: string | null) => {
    if (presetId) {
      // Load the full dedup preset configuration
      const dedupConfig = getDeduplicationPresetConfig(presetId);
      if (dedupConfig) {
        onChange({
          ...config,
          deduplication: {
            ...dedupConfig,
            enabled: config.deduplication.enabled, // Preserve enabled state
          },
        });
      }
    } else {
      // Switch to custom mode, keep current values but clear preset
      onChange({
        ...config,
        deduplication: { ...config.deduplication, dedup_preset: null },
      });
    }
  };


  const updateFuzzy = (updates: Partial<FuzzyConfig>) => {
    onChange({
      ...config,
      deduplication: {
        ...config.deduplication,
        fuzzy: { ...config.deduplication.fuzzy, ...updates },
      },
    });
  };

  const updateSemantic = (updates: Partial<SemanticConfig>) => {
    onChange({
      ...config,
      deduplication: {
        ...config.deduplication,
        semantic: { ...config.deduplication.semantic, ...updates },
      },
    });
  };

  const handleCascadeModeChange = (mode: CascadeMode) => {
    const modeConfig = CASCADE_MODES.find((m) => m.value === mode);
    if (!modeConfig) return;
    onChange({
      ...config,
      deduplication: {
        ...config.deduplication,
        cascade: { mode, ...modeConfig.config },
        fuzzy: { ...config.deduplication.fuzzy, ...modeConfig.fuzzy },
        semantic: {
          ...config.deduplication.semantic,
          ...modeConfig.semantic,
          similarity_metric: config.deduplication.semantic.similarity_metric,
          use_gpu: config.deduplication.semantic.use_gpu,
        },
        normalization: 'full',
        case_sensitive: false,
        ignore_whitespace: true,
      },
    });
  };

  const updateCascade = (updates: Partial<PIICascadeConfig>) => {
    onChange({
      ...config,
      cascade: { ...cascadeConfig, ...updates },
      preset: null,
    });
  };

  return (
    <div>
      {/* PII Detection Section */}
      {(stage === 'all' || stage === 'pii_toxicity') && (
      <div className="config-section config-section-blue">
        <div className="config-section-header">
          <div className="config-section-title">
            <span className="config-section-icon">&#128274;</span>
            <span>PII Detection</span>
          </div>
          <label className="toggle-switch">
            <input
              type="checkbox"
              checked={config.pii_enabled}
              onChange={(e) => updatePIIEnabled(e.target.checked)}
            />
            <span className="toggle-slider"></span>
          </label>
        </div>

        {config.pii_enabled && (
          <div className="config-section-content">
            {/* Quick Presets */}
            <div className="form-label" style={{ marginBottom: '0.5rem' }}>&#9889; Quick Presets</div>
            <div className="preset-cards">
              {PRESETS.map((preset) => (
                <button
                  key={preset.id || 'custom'}
                  className={`preset-card ${config.preset === preset.id ? 'active' : ''}`}
                  onClick={() => handlePresetChange(preset.id)}
                >
                  <span className="preset-card-name">{preset.name}</span>
                </button>
              ))}
            </div>
            {/* Preset Mode Notice */}
            {isPresetMode && activePreset && (
              <div className="preset-mode-notice" style={{ marginTop: '0.75rem' }}>
                <span className="preset-mode-icon">&#9432;</span>
                <span>
                  <strong>{activePreset.name}</strong> preset active. {activePreset.description}.{' '}
                  <button onClick={() => handlePresetChange(null)}>Switch to Custom</button>
                </span>
              </div>
            )}
            {/* Detector Settings */}
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('detector')}>
                <span>Detector Settings</span>
                <span>{expandedSections.detector ? '−' : '+'}</span>
              </div>
              {expandedSections.detector && (
                <div className="accordion-content">
                  <div className="form-group">
                    <label className="form-label">Detector Type</label>
                    <select
                      className="form-select"
                      value={config.detector_type}
                      onChange={(e) => updateConfig({ detector_type: e.target.value as DetectorType })}
                      disabled={isPresetMode}
                    >
                      {DETECTOR_TYPES.map((dt) => (
                        <option key={dt.value} value={dt.value}>
                          {dt.label}
                        </option>
                      ))}
                    </select>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                      {DETECTOR_TYPES.find(d => d.value === config.detector_type)?.description}
                    </div>
                  </div>

                  <div className="form-group">
                    <label className="form-label">Min Confidence ({config.min_confidence})</label>
                    <input
                      type="range"
                      className="form-input"
                      min="0"
                      max="1"
                      step="0.05"
                      value={config.min_confidence}
                      onChange={(e) => updateConfig({ min_confidence: parseFloat(e.target.value) })}
                      disabled={isPresetMode}
                    />
                  </div>

                  {config.detector_type === 'cascade_ensemble' && (
                    <div className="form-group">
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', padding: '0.5rem', backgroundColor: 'var(--surface-secondary)', borderRadius: '4px' }}>
                        <strong>Detectors:</strong> Regex (always) + spaCy + Ab-AI (if installed)
                        <br />
                        <span style={{ fontSize: '0.7rem' }}>
                          Cascade runs detectors in stages. Early exit: {cascadeConfig.early_exit ? 'ON' : 'OFF'}
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Cascade Settings (only for cascade_ensemble) */}
            {config.detector_type === 'cascade_ensemble' && (
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('cascadeSettings')}>
                <span>Cascade Settings</span>
                <span>{expandedSections.cascadeSettings ? '−' : '+'}</span>
              </div>
              {expandedSections.cascadeSettings && (
                <div className="accordion-content">
                  <div className="form-group">
                    <label className={`form-checkbox ${isPresetMode ? 'disabled' : ''}`}>
                      <input
                        type="checkbox"
                        checked={cascadeConfig.early_exit}
                        onChange={(e) => updateCascade({ early_exit: e.target.checked })}
                        disabled={isPresetMode}
                      />
                      Enable Early Exit
                    </label>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginLeft: '1.5rem' }}>
                      {cascadeConfig.early_exit
                        ? 'Skip later stages when confident. Faster but may miss some entities.'
                        : 'Run all stages always. Maximum accuracy but slower.'}
                    </div>
                  </div>

                  {cascadeConfig.early_exit && (
                    <>
                      <div className="form-group">
                        <label className="form-label">
                          spaCy Confidence Threshold ({(cascadeConfig.spacy_confidence_threshold * 100).toFixed(0)}%)
                        </label>
                        <input
                          type="range"
                          className="form-input"
                          min="0.5"
                          max="1"
                          step="0.05"
                          value={cascadeConfig.spacy_confidence_threshold}
                          onChange={(e) => updateCascade({ spacy_confidence_threshold: parseFloat(e.target.value) })}
                          disabled={isPresetMode}
                        />
                        <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                          Skip Ab-AI when spaCy confidence is above this threshold.
                        </div>
                      </div>

                    </>
                  )}
                </div>
              )}
            </div>
            )}

            {/* Action Policy */}
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('action')}>
                <span>Action Policy</span>
                <span>{expandedSections.action ? '−' : '+'}</span>
              </div>
              {expandedSections.action && (
                <div className="accordion-content">
                  <div className="form-group">
                    <label className="form-label">Anonymization Method</label>
                    <select
                      className="form-select"
                      value={config.anonymization.default_method}
                      onChange={(e) =>
                        updateAnonymization({ default_method: e.target.value as AnonymizationMethod })
                      }
                      disabled={isPresetMode}
                    >
                      {ANONYMIZATION_METHODS.map((m) => (
                        <option key={m.value} value={m.value}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  {config.anonymization.default_method === 'mask' && (
                    <div className="form-group">
                      <label className="form-label">Visible Characters</label>
                      <input
                        type="number"
                        className="form-input"
                        min="0"
                        max="10"
                        value={config.anonymization.mask_visible_chars}
                        onChange={(e) =>
                          updateAnonymization({ mask_visible_chars: parseInt(e.target.value) })
                        }
                        disabled={isPresetMode}
                      />
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* PII Types */}
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('piiTypes')}>
                <span>PII Types</span>
                <span>{expandedSections.piiTypes ? '−' : '+'}</span>
              </div>
              {expandedSections.piiTypes && (
                <div className="accordion-content">
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem' }}>
                    {PII_TYPES.map((type) => (
                      <label key={type} className={`form-checkbox ${isPresetMode ? 'disabled' : ''}`}>
                        <input
                          type="checkbox"
                          checked={
                            config.enabled_types === null || config.enabled_types.includes(type)
                          }
                          onChange={() => togglePIIType(type)}
                          disabled={isPresetMode}
                        />
                        {type.replace(/_/g, ' ')}
                      </label>
                    ))}
                  </div>
                </div>
              )}
            </div>

          </div>
        )}
      </div>
      )}

      {/* Content Moderation Section */}
      {(stage === 'all' || stage === 'pii_toxicity') && (
      <div className="config-section config-section-blue">
        <div className="config-section-header">
          <div className="config-section-title">
            <span className="config-section-icon">&#128172;</span>
            <span>Content Moderation</span>
          </div>
          <label className="toggle-switch">
            <input
              type="checkbox"
              checked={config.toxicity.enabled}
              onChange={(e) => updateToxicity({ enabled: e.target.checked })}
            />
            <span className="toggle-slider"></span>
          </label>
        </div>

        {config.toxicity.enabled && (
          <div className="config-section-content">
            {/* Detection Preset */}
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('toxicityPreset')}>
                <span>Detection Preset</span>
                <span>{expandedSections.toxicityPreset ? '−' : '+'}</span>
              </div>
              {expandedSections.toxicityPreset && (
                <div className="accordion-content">
                  <div className="form-group">
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                      {TOXICITY_PRESETS.map((preset) => (
                        <label key={preset.value} className="form-checkbox">
                          <input
                            type="radio"
                            name="toxicity-preset"
                            checked={config.toxicity.preset === preset.value}
                            onChange={() => {
                              const updates: Partial<PIIConfig['toxicity']> = { preset: preset.value };
                              // Reset mask to redact for presets that don't support it
                              if ((preset.value === 'nuanced' || preset.value === 'hatebert') && config.toxicity.anonymization_method === 'mask') {
                                updates.anonymization_method = 'redact';
                              }
                              updateToxicity(updates);
                            }}
                          />
                          <span>
                            <strong>{preset.label}</strong>
                            <br />
                            <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                              {preset.description}
                            </span>
                          </span>
                        </label>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Action Policy */}
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('toxicitySanitization')}>
                <span>Action Policy</span>
                <span>{expandedSections.toxicitySanitization ? '−' : '+'}</span>
              </div>
              {expandedSections.toxicitySanitization && (
                <div className="accordion-content">
                  <div className="form-group">
                    <label className="form-label">Sanitization Method</label>
                    <select
                      className="form-select"
                      value={config.toxicity.anonymization_method}
                      onChange={(e) => updateToxicity({ anonymization_method: e.target.value as ToxicityAnonymizationMethod })}
                    >
                      {SANITIZATION_METHODS
                        .filter((m) => m.availableFor.includes(config.toxicity.preset))
                        .map((m) => (
                          <option key={m.value} value={m.value}>
                            {m.label}
                          </option>
                        ))}
                    </select>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                      {SANITIZATION_METHODS.find((m) => m.value === config.toxicity.anonymization_method)?.description}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Device Selection - only for ML-based presets */}
            {['nuanced', 'hatebert', 'cascade'].includes(config.toxicity.preset) && (
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('toxicityDevice')}>
                <span>Device</span>
                <span>{expandedSections.toxicityDevice ? '−' : '+'}</span>
              </div>
              {expandedSections.toxicityDevice && (
                <div className="accordion-content">
                  <div className="form-group">
                    <div style={{ display: 'flex', gap: '1.5rem' }}>
                      <label className="form-checkbox">
                        <input
                          type="radio"
                          name="toxicity-device"
                          checked={config.toxicity.device === 'cpu'}
                          onChange={() => updateToxicity({ device: 'cpu' })}
                        />
                        <span>
                          <strong>CPU</strong>
                          <br />
                          <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                            Default. Compatible with all systems.
                          </span>
                        </span>
                      </label>
                      <label className="form-checkbox">
                        <input
                          type="radio"
                          name="toxicity-device"
                          checked={config.toxicity.device === 'cuda'}
                          onChange={() => updateToxicity({ device: 'cuda' })}
                        />
                        <span>
                          <strong>GPU (CUDA)</strong>
                          <br />
                          <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                            Faster inference. Requires NVIDIA GPU.
                          </span>
                        </span>
                      </label>
                    </div>
                  </div>
                </div>
              )}
            </div>
            )}

          </div>
        )}
      </div>
      )}

      {/* Deduplication Section */}
      {(stage === 'all' || stage === 'deduplication') && (
      <div className="config-section config-section-blue">
        <div className="config-section-header">
          <div className="config-section-title">
            <span className="config-section-icon">&#128203;</span>
            <span>Deduplication</span>
          </div>
          <label className="toggle-switch">
            <input
              type="checkbox"
              checked={config.deduplication.enabled}
              onChange={(e) => updateDeduplication({ enabled: e.target.checked })}
              disabled={disabled}
            />
            <span className="toggle-slider"></span>
          </label>
        </div>

        {config.deduplication.enabled && (
          <div className="config-section-content">
            {/* Deduplication Method */}
            <div className="form-label" style={{ marginBottom: '0.5rem' }}>&#9889; Quick Presets</div>
            <div className="preset-cards">
              {DEDUP_PRESETS.map((preset) => (
                <button
                  key={preset.id || 'custom'}
                  className={`preset-card ${config.deduplication.dedup_preset === preset.id ? 'active' : ''}`}
                  onClick={() => handleDedupPresetChange(preset.id)}
                  disabled={disabled}
                >
                  <span className="preset-card-name">{preset.name}</span>
                </button>
              ))}
            </div>
            {activeDedupPreset && (
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.5rem' }}>
                {activeDedupPreset.description}
              </div>
            )}

            {/* Cascade Mode Buttons — shown at top when cascade is active */}
            {config.deduplication.dedup_type === 'cascade' && (
              <div style={{ marginTop: '1rem' }}>
                <div className="form-label" style={{ marginBottom: '0.5rem' }}>Cascade Mode</div>
                <div className="preset-cards">
                  {CASCADE_MODES.map((mode) => (
                    <button
                      key={mode.value}
                      className={`preset-card ${config.deduplication.cascade.mode === mode.value ? 'active' : ''}`}
                      onClick={() => handleCascadeModeChange(mode.value)}
                      disabled={disabled}
                    >
                      <span className="preset-card-name">{mode.label}</span>
                    </button>
                  ))}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.5rem' }}>
                  {CASCADE_MODES.find((m) => m.value === config.deduplication.cascade.mode)?.description}
                </div>
              </div>
            )}

            {/* Detector type selector — only in custom, non-cascade mode */}
            {!isDedupPresetMode && config.deduplication.dedup_type !== 'cascade' && (
              <div className="form-group" style={{ marginTop: '1rem' }}>
                <label className="form-label">Detector Type</label>
                <select
                  className="form-select"
                  value={config.deduplication.dedup_type}
                  onChange={(e) => {
                    const newType = e.target.value as DeduplicationType;
                    if (newType === 'cascade') {
                      updateDeduplication({ dedup_type: newType, normalization: 'full', case_sensitive: false, ignore_whitespace: true });
                    } else {
                      updateDeduplication({ dedup_type: newType });
                    }
                  }}
                  disabled={disabled}
                >
                  {DEDUP_TYPES.map((dt) => (
                    <option key={dt.value} value={dt.value}>
                      {dt.label}
                    </option>
                  ))}
                </select>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                  {DEDUP_TYPES.find((d) => d.value === config.deduplication.dedup_type)?.description}
                </div>
              </div>
            )}

            {/* Exact Deduplication Settings */}
            {config.deduplication.dedup_type === 'exact' && (
              <div className="accordion-section">
                <div className="accordion-header" onClick={() => toggleSection('deduplicationSettings')}>
                  <span>Hash Settings</span>
                  <span>{expandedSections.deduplicationSettings ? '−' : '+'}</span>
                </div>
                {expandedSections.deduplicationSettings && (
                  <div className="accordion-content">
                    <div className="form-group">
                      <label className="form-label">Hash Algorithm</label>
                      <select
                        className="form-select"
                        value={config.deduplication.hash_algorithm}
                        onChange={(e) => updateDeduplication({ hash_algorithm: e.target.value as HashAlgorithm })}
                        disabled={isDedupPresetMode || disabled}
                      >
                        {HASH_ALGORITHMS.map((alg) => (
                          <option key={alg.value} value={alg.value}>
                            {alg.label}
                          </option>
                        ))}
                      </select>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                        {HASH_ALGORITHMS.find((a) => a.value === config.deduplication.hash_algorithm)?.description}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Fuzzy Deduplication Settings */}
            {config.deduplication.dedup_type === 'fuzzy' && (
              <>
                <div className="form-group" style={{ marginTop: '0.75rem' }}>
                  <label className="form-label">Tokenization Method</label>
                  <select
                    className="form-select"
                    value={config.deduplication.fuzzy.tokenization}
                    onChange={(e) => updateFuzzy({ tokenization: e.target.value as TokenizationMethod })}
                    disabled={isDedupPresetMode || disabled}
                  >
                    {TOKENIZATION_METHODS.map((tok) => (
                      <option key={tok.value} value={tok.value}>
                        {tok.label}
                      </option>
                    ))}
                  </select>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                    {TOKENIZATION_METHODS.find((t) => t.value === config.deduplication.fuzzy.tokenization)?.description}
                  </div>
                </div>

                {(config.deduplication.fuzzy.tokenization === 'ngrams' ||
                  config.deduplication.fuzzy.tokenization === 'shingles') && (
                  <div className="form-group">
                    <label className="form-label">
                      N-gram Size ({config.deduplication.fuzzy.ngram_size})
                    </label>
                    <input
                      type="range"
                      className="form-input"
                      min="2"
                      max="7"
                      step="1"
                      value={config.deduplication.fuzzy.ngram_size}
                      onChange={(e) => updateFuzzy({ ngram_size: parseInt(e.target.value) })}
                      disabled={isDedupPresetMode || disabled}
                    />
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                      {config.deduplication.fuzzy.tokenization === 'ngrams'
                        ? 'Number of characters per token.'
                        : 'Number of words per shingle.'}
                    </div>
                  </div>
                )}
              </>
            )}

            {/* Semantic Deduplication Settings */}
            {config.deduplication.dedup_type === 'semantic' && (
              <div className="form-group" style={{ marginTop: '0.75rem' }}>
                <label className="form-label">Embedding Model</label>
                <select
                  className="form-select"
                  value={config.deduplication.semantic.model_name}
                  onChange={(e) => updateSemantic({ model_name: e.target.value })}
                  disabled={isDedupPresetMode || disabled}
                >
                  {SEMANTIC_MODELS.map((model) => (
                    <option key={model.value} value={model.value}>
                      {model.label}
                    </option>
                  ))}
                </select>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                  {SEMANTIC_MODELS.find((m) => m.value === config.deduplication.semantic.model_name)?.description}
                </div>
              </div>
            )}

            {/* Shared Normalization Settings */}
            <div className="accordion-section">
              <div className="accordion-header" onClick={() => toggleSection('deduplicationSettings')}>
                <span>Normalization</span>
                <span>{expandedSections.deduplicationSettings ? '−' : '+'}</span>
              </div>
              {expandedSections.deduplicationSettings && (
                <div className="accordion-content">
                  <div className="form-group">
                    <label className="form-label">Text Normalization</label>
                    <select
                      className="form-select"
                      value={config.deduplication.normalization}
                      onChange={(e) => updateDeduplication({ normalization: e.target.value as NormalizationMethod })}
                      disabled={isDedupPresetMode || disabled}
                    >
                      {NORMALIZATION_METHODS.map((norm) => (
                        <option key={norm.value} value={norm.value}>
                          {norm.label}
                        </option>
                      ))}
                    </select>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                      {NORMALIZATION_METHODS.find((n) => n.value === config.deduplication.normalization)?.description}
                    </div>
                  </div>

                  <div className="form-group">
                    <label className={`form-checkbox ${isDedupPresetMode || disabled ? 'disabled' : ''}`}>
                      <input
                        type="checkbox"
                        checked={config.deduplication.case_sensitive}
                        onChange={(e) => updateDeduplication({ case_sensitive: e.target.checked })}
                        disabled={isDedupPresetMode || disabled}
                      />
                      Case Sensitive
                    </label>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginLeft: '1.5rem' }}>
                      When enabled, "Hello" and "hello" are treated as different texts.
                    </div>
                  </div>

                  <div className="form-group">
                    <label className={`form-checkbox ${isDedupPresetMode || disabled ? 'disabled' : ''}`}>
                      <input
                        type="checkbox"
                        checked={config.deduplication.ignore_whitespace}
                        onChange={(e) => updateDeduplication({ ignore_whitespace: e.target.checked })}
                        disabled={isDedupPresetMode || disabled}
                      />
                      Ignore Whitespace Differences
                    </label>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginLeft: '1.5rem' }}>
                      Normalize multiple spaces/tabs to single space before comparison.
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
      )}

    </div>
  );
}
