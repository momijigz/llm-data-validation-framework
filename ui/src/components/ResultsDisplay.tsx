import { useState, useMemo, useRef, useEffect } from 'react';
import { ProcessingResponse, RecordResult, DefaultAction, ToxicityLevel, PIIEntity } from '../types';
import { downloadResults, generatePDFReport, DedupSummary } from '../api';
import SummaryDashboard from './SummaryDashboard';
import DeduplicationResultsTable from './DeduplicationResultsTable';

const PAGE_SIZE_OPTIONS = [10, 25, 50, 100];
// Check if an action is a sanitization method (not pass/remove/flag)
const isSanitizeAction = (action: string) => ['anonymize', 'redact', 'hash', 'mask'].includes(action);

const getToxicityBadge = (level: ToxicityLevel | undefined) => {
  if (!level || level === 'NONE') return null;
  const badges: Record<string, { color: string; bg: string; label: string }> = {
    LOW: { color: '#854d0e', bg: '#fef9c3', label: 'Low' },
    MEDIUM: { color: '#9a3412', bg: '#ffedd5', label: 'Medium' },
    HIGH: { color: '#991b1b', bg: '#fee2e2', label: 'High' },
    SEVERE: { color: '#fff', bg: '#dc2626', label: 'Severe' },
  };
  const badge = badges[level];
  if (!badge) return null;
  return (
    <span style={{
      padding: '0.125rem 0.5rem',
      borderRadius: '9999px',
      fontSize: '0.75rem',
      fontWeight: 500,
      color: badge.color,
      background: badge.bg,
    }}>
      {badge.label}
    </span>
  );
};

const getPIIPills = (entities: PIIEntity[], confidenceThreshold: number) => {
  if (!entities || entities.length === 0) return null;

  const detectedCount = entities.filter(e => e.confidence >= confidenceThreshold).length;
  const flaggedCount = entities.filter(e => e.confidence < confidenceThreshold).length;

  return (
    <div style={{ display: 'flex', gap: '0.25rem', flexWrap: 'wrap' }}>
      {detectedCount > 0 && (
        <span style={{
          padding: '0.125rem 0.5rem',
          borderRadius: '9999px',
          fontSize: '0.75rem',
          fontWeight: 500,
          color: '#166534',
          background: '#dcfce7',
        }}>
          {detectedCount} detected
        </span>
      )}
      {flaggedCount > 0 && (
        <span style={{
          padding: '0.125rem 0.5rem',
          borderRadius: '9999px',
          fontSize: '0.75rem',
          fontWeight: 500,
          color: '#92400e',
          background: '#fef3c7',
        }}>
          {flaggedCount} flagged
        </span>
      )}
    </div>
  );
};

type TabType = 'summary' | 'records';
type StageType = 'deduplication' | 'pii_toxicity';

interface ResultsDisplayProps {
  response: ProcessingResponse;
  preset: string | null;
  dedupSummary?: DedupSummary | null;
  onMarkComplete?: () => void;
  isComplete?: boolean;
  onReset?: () => void;
}

export default function ResultsDisplay({ response, preset, dedupSummary, onMarkComplete, isComplete, onReset }: ResultsDisplayProps) {
  const [activeTab, setActiveTab] = useState<TabType>('summary');
  const [expandedRow, setExpandedRow] = useState<string | null>(null);
  const [filter, setFilter] = useState<string>('all');
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const [piiActionOverrides, setPiiActionOverrides] = useState<Record<string, DefaultAction>>({});
  const [toxicActionOverrides, setToxicActionOverrides] = useState<Record<string, DefaultAction>>({});

  // Stage management
  const configUsed = response.config_used as { deduplication?: { enabled?: boolean }; pii_enabled?: boolean; toxicity?: { enabled?: boolean } };
  const deduplicationEnabled = configUsed?.deduplication?.enabled === true;
  const piiOrToxicityEnabled = configUsed?.pii_enabled === true || configUsed?.toxicity?.enabled === true;
  const [activeStage, setActiveStage] = useState<StageType>(
    deduplicationEnabled ? 'deduplication' : 'pii_toxicity'
  );

  const { stats, results } = response;

  // Filter results for Stage 2 (exclude duplicates)
  const stage2Results = useMemo(() => {
    return results.filter((r) => r.deduplication?.is_duplicate !== true);
  }, [results]);

  const getPiiAction = (result: RecordResult): DefaultAction => {
    return piiActionOverrides[result.id] || (result.pii_action as DefaultAction) || 'pass';
  };

  const getToxicAction = (result: RecordResult): DefaultAction => {
    return toxicActionOverrides[result.id] || (result.toxic_action as DefaultAction) || 'pass';
  };

  const handlePiiActionChange = (recordId: string, newAction: DefaultAction) => {
    setPiiActionOverrides(prev => ({ ...prev, [recordId]: newAction }));
    if (newAction === 'remove') {
      setToxicActionOverrides(prev => ({ ...prev, [recordId]: 'remove' }));
    }
  };

  const handleToxicActionChange = (recordId: string, newAction: DefaultAction) => {
    setToxicActionOverrides(prev => ({ ...prev, [recordId]: newAction }));
    if (newAction === 'remove') {
      setPiiActionOverrides(prev => ({ ...prev, [recordId]: 'remove' }));
    }
  };


  const filteredResults = useMemo(() => {
    // Use stage2Results (non-duplicates) for filtering in Stage 2 view
    return stage2Results.filter((r) => {
      if (filter === 'all') return true;
      if (filter === 'pii') return (r.pii_count ?? 0) > 0;
      if (filter === 'toxic') return r.toxicity?.is_toxic === true;
      if (filter === 'toxic_high') return r.toxicity?.level === 'HIGH' || r.toxicity?.level === 'SEVERE';
      if (filter === 'anonymize') return isSanitizeAction(r.action);
      return r.action === filter;
    });
  }, [stage2Results, filter]);

  // Check if toxicity detection was enabled
  const hasToxicityResults = stage2Results.some(r => r.toxicity !== undefined);

  const totalPages = Math.ceil(filteredResults.length / pageSize);
  const startIndex = (currentPage - 1) * pageSize;
  const endIndex = startIndex + pageSize;
  const paginatedResults = filteredResults.slice(startIndex, endIndex);

  const handleFilterChange = (newFilter: string) => {
    setFilter(newFilter);
    setCurrentPage(1);
  };

  const handlePageSizeChange = (newSize: number) => {
    setPageSize(newSize);
    setCurrentPage(1);
  };

  const goToPage = (page: number) => {
    setCurrentPage(Math.max(1, Math.min(page, totalPages)));
  };

  const getPageNumbers = () => {
    const pages: (number | string)[] = [];
    const maxVisiblePages = 5;

    if (totalPages <= maxVisiblePages) {
      for (let i = 1; i <= totalPages; i++) pages.push(i);
    } else {
      pages.push(1);
      if (currentPage > 3) pages.push('...');

      const start = Math.max(2, currentPage - 1);
      const end = Math.min(totalPages - 1, currentPage + 1);

      for (let i = start; i <= end; i++) pages.push(i);

      if (currentPage < totalPages - 2) pages.push('...');
      pages.push(totalPages);
    }
    return pages;
  };

  const toggleRow = (id: string) => {
    setExpandedRow(expandedRow === id ? null : id);
  };

  const handleDownloadReport = () => {
    generatePDFReport(response, preset, dedupSummary);
  };

  if (isComplete) {
    return (
      <div className="completion-pane">
        <div className="completion-icon">&#10003;</div>
        <h2>Analysis Complete</h2>
        <p className="completion-summary">
          Processed {stats.records_processed} records with {stats.pii_detected} PII entities detected.
        </p>
        <div className="completion-actions">
          <button
            className="btn btn-primary"
            onClick={() => downloadResults(results, 'jsonl', piiActionOverrides, toxicActionOverrides)}
          >
            Export Data
          </button>
          <button
            className="btn btn-secondary"
            onClick={handleDownloadReport}
          >
            Download Report
          </button>
          <button
            className="btn btn-outline"
            onClick={onReset}
          >
            New Analysis
          </button>
        </div>
      </div>
    );
  }

  return (
    <div>
      {/* Stage Navigation - Only show if both stages are enabled */}
      {deduplicationEnabled && piiOrToxicityEnabled && (
        <div className="stage-tabs" style={{ marginBottom: '1rem' }}>
          <button
            className={`stage-btn ${activeStage === 'deduplication' ? 'active' : ''}`}
            onClick={() => setActiveStage('deduplication')}
            style={{
              padding: '0.75rem 1.5rem',
              border: 'none',
              borderRadius: '8px 0 0 8px',
              cursor: 'pointer',
              fontWeight: 600,
              fontSize: '0.875rem',
              background: activeStage === 'deduplication' ? 'var(--primary-color)' : '#e5e7eb',
              color: activeStage === 'deduplication' ? 'white' : 'var(--text-secondary)',
              transition: 'all 0.2s',
            }}
          >
            Stage 1: Deduplication
            {stats.records_deduplicated !== undefined && stats.records_deduplicated > 0 && (
              <span
                style={{
                  marginLeft: '0.5rem',
                  padding: '0.125rem 0.5rem',
                  borderRadius: '9999px',
                  fontSize: '0.7rem',
                  background: activeStage === 'deduplication' ? 'rgba(255,255,255,0.2)' : '#fbbf24',
                  color: activeStage === 'deduplication' ? 'white' : '#92400e',
                }}
              >
                {stats.records_deduplicated} removed
              </span>
            )}
          </button>
          <button
            className={`stage-btn ${activeStage === 'pii_toxicity' ? 'active' : ''}`}
            onClick={() => setActiveStage('pii_toxicity')}
            style={{
              padding: '0.75rem 1.5rem',
              border: 'none',
              borderRadius: '0 8px 8px 0',
              cursor: 'pointer',
              fontWeight: 600,
              fontSize: '0.875rem',
              background: activeStage === 'pii_toxicity' ? 'var(--primary-color)' : '#e5e7eb',
              color: activeStage === 'pii_toxicity' ? 'white' : 'var(--text-secondary)',
              transition: 'all 0.2s',
            }}
          >
            Stage 2: PII & Toxicity
            <span
              style={{
                marginLeft: '0.5rem',
                padding: '0.125rem 0.5rem',
                borderRadius: '9999px',
                fontSize: '0.7rem',
                background: activeStage === 'pii_toxicity' ? 'rgba(255,255,255,0.2)' : '#dbeafe',
                color: activeStage === 'pii_toxicity' ? 'white' : '#1e40af',
              }}
            >
              {stage2Results.length} records
            </span>
          </button>
        </div>
      )}

      {/* Stage 1: Deduplication Results */}
      {activeStage === 'deduplication' && deduplicationEnabled && (
        <DeduplicationResultsTable
          response={response}
          onContinueToStage2={piiOrToxicityEnabled ? () => setActiveStage('pii_toxicity') : undefined}
        />
      )}

      {/* Stage 2: PII & Toxicity Results */}
      {(activeStage === 'pii_toxicity' || !deduplicationEnabled) && (
        <>
          {/* Tab Navigation */}
          <div className="results-tabs">
            <button
              className={`tab-btn ${activeTab === 'summary' ? 'active' : ''}`}
              onClick={() => setActiveTab('summary')}
            >
              Summary Dashboard
            </button>
            <button
              className={`tab-btn ${activeTab === 'records' ? 'active' : ''}`}
              onClick={() => setActiveTab('records')}
            >
              Records ({stage2Results.length})
            </button>
          </div>

          {/* Tab Content */}
          {activeTab === 'summary' ? (
            <SummaryDashboard response={response} preset={preset} piiActionOverrides={piiActionOverrides} toxicActionOverrides={toxicActionOverrides} />
          ) : (
            <>
              {/* Stats Overview */}
              <div className="card">
                <h2 className="card-header">Stage 2: PII & Toxicity Summary</h2>
                <div className="stats-grid">
                  <div className="stat-card">
                    <div className="stat-value">{stage2Results.length}</div>
                    <div className="stat-label">Total Records</div>
                  </div>
                  <div className="stat-card success">
                    <div className="stat-value">
                      {stage2Results.filter(r =>
                        (r.pii_status === 'clean' || !configUsed?.pii_enabled) &&
                        (r.toxic_status === 'clean' || !configUsed?.toxicity?.enabled)
                      ).length}
                    </div>
                    <div className="stat-label">Clean</div>
                  </div>
                  {configUsed?.toxicity?.enabled && (
                    <div className="stat-card warning">
                      <div className="stat-value">{stats.records_with_toxicity ?? 0}</div>
                      <div className="stat-label">Toxic Records</div>
                    </div>
                  )}
                  {configUsed?.pii_enabled && (
                    <div className="stat-card">
                      <div className="stat-value">
                        {stage2Results.filter(r => r.pii_count && r.pii_count > 0).length}
                      </div>
                      <div className="stat-label">PII Records</div>
                    </div>
                  )}
                  {configUsed?.pii_enabled && configUsed?.toxicity?.enabled && (
                    <div className="stat-card">
                      <div className="stat-value">
                        {stage2Results.filter(r =>
                          (r.pii_count && r.pii_count > 0) && r.toxicity?.is_toxic === true
                        ).length}
                      </div>
                      <div className="stat-label">PII + Toxic (Overlap)</div>
                    </div>
                  )}
                </div>
                {configUsed?.pii_enabled && configUsed?.toxicity?.enabled && (
                  <div style={{ marginTop: '0.75rem', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                    Note: Toxic and PII categories are not mutually exclusive — a record can appear in both. Clean + Toxic + PII − Overlap = Total.
                  </div>
                )}
              </div>

          {/* Results Table */}
          <div className="card">
            <div className="results-header">
              <h2 className="card-header" style={{ margin: 0 }}>
                Results ({filteredResults.length})
              </h2>
              <div style={{ display: 'flex', gap: '0.5rem' }}>
                <select
                  className="form-select"
                  style={{ width: 'auto' }}
                  value={filter}
                  onChange={(e) => handleFilterChange(e.target.value)}
                >
                  <option value="all">All Records</option>
                  <option value="pii">With PII</option>
                  {hasToxicityResults && (
                    <>
                      <option value="toxic">With Toxicity</option>
                      <option value="toxic_high">High Severity Toxicity</option>
                    </>
                  )}
                  <option value="pass">Clean (Pass)</option>
                  <option value="anonymize">Anonymized</option>
                  <option value="remove">Removed</option>
                  <option value="flag">Flagged</option>
                </select>
                {onMarkComplete && !isComplete && (
                  <button
                    className="btn btn-primary"
                    onClick={onMarkComplete}
                  >
                    Mark Complete
                  </button>
                )}
              </div>
            </div>

            {filteredResults.length === 0 ? (
              <div className="empty-state">
                <p>No records match the selected filter</p>
              </div>
            ) : (
              <>
                <div style={{ overflowX: 'auto' }}>
                  <table className="results-table">
                    <thead>
                      <tr>
                        <th style={{ width: '60px' }}>ID</th>
                        <th>Text Preview</th>
                        <th style={{ width: '140px' }}>PII</th>
                        {configUsed?.pii_enabled && <th style={{ width: '100px' }}>PII Action</th>}
                        {hasToxicityResults && <th style={{ width: '90px' }}>Toxicity</th>}
                        {hasToxicityResults && <th style={{ width: '100px' }}>Toxic Action</th>}
                        <th style={{ width: '40px' }}></th>
                      </tr>
                    </thead>
                    <tbody>
                      {paginatedResults.map((result) => (
                        <>
                          <tr key={result.id} onClick={() => toggleRow(result.id)} style={{ cursor: 'pointer' }}>
                            <td>{result.id}</td>
                            <td>
                              <div
                                style={{
                                  maxWidth: '300px',
                                  overflow: 'hidden',
                                  textOverflow: 'ellipsis',
                                  whiteSpace: 'nowrap',
                                }}
                              >
                                {result.original_text}
                              </div>
                            </td>
                            <td>
                              {getPIIPills(
                                result.pii_entities || [],
                                (response.config_used?.action_policy as any)?.confidence_threshold ?? 0.7
                              )}
                            </td>
                            {configUsed?.pii_enabled && (
                              <td>
                                <ActionDropdown
                                  currentAction={getPiiAction(result)}
                                  onChange={(action) => handlePiiActionChange(result.id, action)}
                                  sanitizeMethod={((response.config_used as any)?.anonymization_method || 'redact') as DefaultAction}
                                />
                              </td>
                            )}
                            {hasToxicityResults && (
                              <td>{getToxicityBadge(result.toxicity?.level)}</td>
                            )}
                            {hasToxicityResults && (
                              <td>
                                <ActionDropdown
                                  currentAction={getToxicAction(result)}
                                  onChange={(action) => handleToxicActionChange(result.id, action)}
                                  sanitizeMethod={((response.config_used as any)?.toxicity?.anonymization_method || 'redact') as DefaultAction}
                                />
                              </td>
                            )}
                            <td>{expandedRow === result.id ? '▲' : '▼'}</td>
                          </tr>
                          {expandedRow === result.id && (
                            <tr key={`${result.id}-expanded`}>
                              <td colSpan={3 + (configUsed?.pii_enabled ? 1 : 0) + (hasToxicityResults ? 2 : 0) + 1} style={{ background: 'var(--bg-color)' }}>
                                <RecordDetails result={result} piiAction={getPiiAction(result)} toxicAction={getToxicAction(result)} confidenceThreshold={(response.config_used?.action_policy as any)?.confidence_threshold ?? 0.7} />
                              </td>
                            </tr>
                          )}
                        </>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Pagination Controls */}
                <div className="pagination">
                  <div className="pagination-info">
                    Showing {startIndex + 1}-{Math.min(endIndex, filteredResults.length)} of {filteredResults.length} records
                  </div>

                  <div className="pagination-controls">
                    <button
                      className="pagination-btn"
                      onClick={() => goToPage(currentPage - 1)}
                      disabled={currentPage === 1}
                    >
                      Prev
                    </button>

                    {getPageNumbers().map((page, idx) =>
                      typeof page === 'number' ? (
                        <button
                          key={idx}
                          className={`pagination-btn ${currentPage === page ? 'active' : ''}`}
                          onClick={() => goToPage(page)}
                        >
                          {page}
                        </button>
                      ) : (
                        <span key={idx} className="pagination-ellipsis">
                          {page}
                        </span>
                      )
                    )}

                    <button
                      className="pagination-btn"
                      onClick={() => goToPage(currentPage + 1)}
                      disabled={currentPage === totalPages}
                    >
                      Next
                    </button>
                  </div>

                  <div className="pagination-size">
                    <label>
                      Rows:
                      <select
                        className="form-select"
                        value={pageSize}
                        onChange={(e) => handlePageSizeChange(Number(e.target.value))}
                      >
                        {PAGE_SIZE_OPTIONS.map((size) => (
                          <option key={size} value={size}>
                            {size}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>
              </>
            )}
          </div>
            </>
          )}
        </>
      )}
    </div>
  );
}

const getActionBadgeClass = (action: string) => {
  if (action === 'pass') return 'badge badge-pass';
  if (action === 'remove') return 'badge badge-remove';
  if (action === 'flag') return 'badge badge-flag';
  if (isSanitizeAction(action)) return 'badge badge-anonymize';
  return 'badge';
};

interface ActionDropdownProps {
  currentAction: DefaultAction;
  onChange: (action: DefaultAction) => void;
  sanitizeMethod: DefaultAction;  // actual method: "redact", "hash", "mask"
}

function ActionDropdown({ currentAction, onChange, sanitizeMethod }: ActionDropdownProps) {
  const [isOpen, setIsOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    };

    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
    }
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [isOpen]);

  // Dropdown options: pass, the actual method name, remove
  const actionOptions: DefaultAction[] = ['pass', sanitizeMethod, 'remove'];

  // Display label: show the actual action name
  const displayAction = isSanitizeAction(currentAction) ? sanitizeMethod : currentAction;

  const handleToggle = (e: React.MouseEvent) => {
    e.stopPropagation();
    setIsOpen(!isOpen);
  };

  const handleSelect = (action: DefaultAction, e: React.MouseEvent) => {
    e.stopPropagation();
    onChange(action);
    setIsOpen(false);
  };

  return (
    <div className="action-dropdown" ref={dropdownRef}>
      <button
        className={`action-dropdown-trigger ${getActionBadgeClass(displayAction)}`}
        onClick={handleToggle}
        type="button"
      >
        {displayAction}
        <span className="dropdown-arrow">{isOpen ? '▲' : '▼'}</span>
      </button>
      {isOpen && (
        <div className="action-dropdown-menu">
          {actionOptions
            .map((action) => (
              <button
                key={action}
                className={`action-dropdown-item ${action === displayAction ? 'selected' : ''}`}
                onClick={(e) => handleSelect(action, e)}
                type="button"
              >
                <span className={getActionBadgeClass(action)}>{action}</span>
              </button>
            ))}
        </div>
      )}
    </div>
  );
}

function HighlightedText({ text, entities, confidenceThreshold }: { text: string; entities: PIIEntity[]; confidenceThreshold: number }) {
  if (!entities || entities.length === 0) return <>{text}</>;

  const sorted = [...entities].sort((a, b) => (a.start ?? 0) - (b.start ?? 0));

  const parts: JSX.Element[] = [];
  let lastIndex = 0;

  sorted.forEach((entity, idx) => {
    const start = entity.start ?? text.indexOf(entity.text, lastIndex);
    const end = entity.end ?? start + entity.text.length;
    if (start < 0) return;

    if (start > lastIndex) {
      parts.push(<span key={`text-${idx}`}>{text.slice(lastIndex, start)}</span>);
    }

    const isDetected = entity.confidence >= confidenceThreshold;
    parts.push(
      <span
        key={`entity-${idx}`}
        title={`${entity.pii_type} (${(entity.confidence * 100).toFixed(0)}%) — ${isDetected ? 'Detected' : 'Flagged'}`}
        style={{
          padding: '0.125rem 0.5rem',
          borderRadius: '9999px',
          fontSize: '0.75rem',
          fontWeight: 500,
          color: isDetected ? '#166534' : '#92400e',
          background: isDetected ? '#dcfce7' : '#fef3c7',
        }}
      >
        {text.slice(start, end)}
      </span>
    );
    lastIndex = end;
  });

  if (lastIndex < text.length) {
    parts.push(<span key="text-end">{text.slice(lastIndex)}</span>);
  }

  return <>{parts}</>;
}

function RecordDetails({ result, piiAction, toxicAction, confidenceThreshold }: { result: RecordResult; piiAction: DefaultAction; toxicAction: DefaultAction; confidenceThreshold: number }) {
  const getOutputText = () => {
    // If either action is remove, the whole record is removed
    if (piiAction === 'remove' || toxicAction === 'remove') {
      return null;
    }

    const piiApplied = piiAction !== 'pass' && result.pii_cleaned_text;
    const toxicApplied = toxicAction !== 'pass' && result.toxic_cleaned_text;

    if (piiApplied && toxicApplied) {
      return result.cleaned_text || result.original_text;
    } else if (piiApplied) {
      return result.pii_cleaned_text!;
    } else if (toxicApplied) {
      return result.toxic_cleaned_text!;
    }
    return result.original_text;
  };

  const getOutputLabel = () => {
    if (piiAction === 'remove' || toxicAction === 'remove') {
      return 'OUTPUT (REMOVED)';
    }
    const labels: string[] = [];
    if (isSanitizeAction(piiAction)) labels.push('PII');
    if (isSanitizeAction(toxicAction)) labels.push('TOXICITY');
    if (labels.length > 0) {
      return `OUTPUT (${labels.join(' + ')} SANITIZED)`;
    }
    if (piiAction === 'flag') return 'OUTPUT (FLAGGED)';
    return 'OUTPUT (PASS THROUGH)';
  };

  const outputText = getOutputText();

  return (
    <div style={{ padding: '1rem' }}>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
        <div>
          <h4 style={{ fontSize: '0.75rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>
            ORIGINAL TEXT
          </h4>
          <div className="text-preview">
            <HighlightedText
              text={result.original_text}
              entities={result.pii_entities || []}
              confidenceThreshold={confidenceThreshold}
            />
          </div>
          {(result.pii_entities?.length ?? 0) > 0 && (
            <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.375rem', fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                <span style={{ display: 'inline-block', width: '10px', height: '10px', borderRadius: '9999px', background: '#dcfce7', border: '1px solid #166534' }} />
                Detected
              </span>
              <span style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                <span style={{ display: 'inline-block', width: '10px', height: '10px', borderRadius: '9999px', background: '#fef3c7', border: '1px solid #92400e' }} />
                Flagged
              </span>
            </div>
          )}
        </div>
        <div>
          <h4 style={{ fontSize: '0.75rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>
            {getOutputLabel()}
          </h4>
          {outputText !== null ? (
            <div className="text-preview">
              {outputText}
            </div>
          ) : (
            <div className="text-preview" style={{ color: 'var(--error-color)', fontStyle: 'italic' }}>
              [This record was removed from output]
            </div>
          )}
        </div>
      </div>

      {(result.pii_entities?.length ?? 0) > 0 && (
        <div style={{ marginTop: '1rem' }}>
          <h4 style={{ fontSize: '0.75rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-secondary)' }}>
            DETECTED PII ({result.pii_entities!.length})
          </h4>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            {result.pii_entities!.map((entity, idx) => {
              const isDetected = entity.confidence >= confidenceThreshold;
              return (
                <div
                  key={idx}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    padding: '0.5rem',
                    background: 'white',
                    borderRadius: '4px',
                    fontSize: '0.8125rem',
                  }}
                >
                  <span className="pii-tag">{entity.pii_type}</span>
                  <code style={{
                    flex: 1,
                    background: isDetected ? '#dcfce7' : '#fef3c7',
                    color: isDetected ? '#166534' : '#92400e',
                    padding: '0.125rem 0.375rem',
                    borderRadius: '2px',
                  }}>
                    {entity.text}
                  </code>
                  <span style={{
                    padding: '0.125rem 0.5rem',
                    borderRadius: '9999px',
                    fontSize: '0.7rem',
                    fontWeight: 500,
                    color: isDetected ? '#166534' : '#92400e',
                    background: isDetected ? '#dcfce7' : '#fef3c7',
                  }}>
                    {isDetected ? 'detected' : 'flagged'}
                  </span>
                  <span style={{ color: 'var(--text-secondary)', fontSize: '0.75rem' }}>
                    {(entity.confidence * 100).toFixed(0)}% - {entity.detector}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {result.toxicity && (result.toxicity.spans?.length > 0 || result.toxicity.stages_run) && (
        <div style={{ marginTop: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '0.5rem' }}>
            <h4 style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)', margin: 0 }}>
              DETECTED TOXICITY ({result.toxicity.spans?.length || 0})
            </h4>
            {result.toxicity.stages_run && result.toxicity.stages_run.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>Stages:</span>
                {[1, 2, 3].map((stage) => {
                  const ran = result.toxicity?.stages_run?.includes(stage);
                  const stageLabels: Record<number, string> = { 1: 'Lexical', 2: 'Detoxify', 3: 'Toxic-BERT' };
                  return (
                    <span
                      key={stage}
                      title={`${stageLabels[stage]} ${ran ? '(executed)' : '(skipped)'}`}
                      style={{
                        padding: '0.125rem 0.375rem',
                        borderRadius: '4px',
                        fontSize: '0.65rem',
                        fontWeight: 500,
                        background: ran ? '#dcfce7' : '#f3f4f6',
                        color: ran ? '#166534' : '#9ca3af',
                        border: ran ? '1px solid #86efac' : '1px solid #e5e7eb',
                      }}
                    >
                      {stage}
                    </span>
                  );
                })}
                {result.toxicity.stages_run.length < 3 && (
                  <span style={{ fontSize: '0.65rem', color: '#22c55e', marginLeft: '0.25rem' }}>
                    (early exit)
                  </span>
                )}
              </div>
            )}
          </div>
          {result.toxicity.spans && result.toxicity.spans.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {result.toxicity.spans.map((span, idx) => (
                <div
                  key={idx}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    padding: '0.5rem',
                    background: 'white',
                    borderRadius: '4px',
                    fontSize: '0.8125rem',
                  }}
                >
                  <span className="toxicity-tag">{span.category || span.toxicity_type || 'TOXIC'}</span>
                  <code style={{ flex: 1, background: '#fee2e2', padding: '0.125rem 0.375rem', borderRadius: '2px' }}>
                    {span.text}
                  </code>
                  <span style={{ color: 'var(--text-secondary)', fontSize: '0.75rem' }}>
                    {(span.confidence * 100).toFixed(0)}% - {span.level}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
