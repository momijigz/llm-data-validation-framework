import { useState, useMemo, useCallback, useEffect } from 'react';
import { ProcessingResponse, RecordResult, DuplicateGroup } from '../types';

const PAGE_SIZE_OPTIONS = [10, 25, 50, 100];

export type DeduplicationAction = 'KEEP' | 'REMOVE';

export interface RecordAction {
  id: string;
  action: DeduplicationAction;
}

interface DeduplicationResultsTableProps {
  response: ProcessingResponse;
  onContinueToStage2?: (filteredResults: RecordResult[]) => void;
  onDownloadAll?: (allResults: RecordResult[]) => void;
  onDownloadCleaned?: (cleanedResults: RecordResult[]) => void;
  onDownloadReport?: () => void;
}

export default function DeduplicationResultsTable({ response, onContinueToStage2, onDownloadAll, onDownloadCleaned, onDownloadReport }: DeduplicationResultsTableProps) {
  const [expandedRow, setExpandedRow] = useState<string | null>(null);
  const [filter, setFilter] = useState<string>('all');
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);

  const { stats, results, duplicate_groups } = response;

  // Initialize actions: duplicates default to REMOVE, unique records to KEEP
  const getInitialActions = useCallback((): Record<string, DeduplicationAction> => {
    const actions: Record<string, DeduplicationAction> = {};
    results.forEach((r) => {
      actions[r.id] = r.deduplication?.is_duplicate ? 'REMOVE' : 'KEEP';
    });
    return actions;
  }, [results]);

  const [recordActions, setRecordActions] = useState<Record<string, DeduplicationAction>>(() => getInitialActions());
  const [appliedActions, setAppliedActions] = useState<Record<string, DeduplicationAction>>(() => getInitialActions());

  // Reset actions when results change
  useEffect(() => {
    const initial = getInitialActions();
    setRecordActions(initial);
    setAppliedActions(initial);
  }, [getInitialActions]);

  // Check if there are pending changes
  const hasPendingChanges = useMemo(() => {
    return Object.keys(recordActions).some((id) => recordActions[id] !== appliedActions[id]);
  }, [recordActions, appliedActions]);

  // Count changes
  const changesSummary = useMemo(() => {
    let toRemove = 0;
    let toKeep = 0;
    results.forEach((r) => {
      if (recordActions[r.id] === 'REMOVE') toRemove++;
      else toKeep++;
    });
    return { toRemove, toKeep };
  }, [results, recordActions]);

  // Handle action change for a record
  const handleActionChange = (recordId: string, action: DeduplicationAction) => {
    setRecordActions((prev) => ({ ...prev, [recordId]: action }));
  };

  // Apply changes
  const handleApplyChanges = () => {
    setAppliedActions({ ...recordActions });
  };

  // Get filtered results based on applied actions (records to keep)
  const getFilteredResults = useCallback((): RecordResult[] => {
    return results
      .filter((r) => appliedActions[r.id] === 'KEEP')
      .map((r) => ({
        ...r,
        action: 'pass', // Override action to 'pass' for kept records
        // Status comes from backend: "duplicate" for duplicates, "clean" for unique
      }));
  }, [results, appliedActions]);

  // Get ALL results with proper action/status for download
  const getAllResultsForDownload = useCallback((): RecordResult[] => {
    return results.map((r) => ({
      ...r,
      action: appliedActions[r.id] === 'KEEP' ? 'pass' : 'remove',
      // Status from backend reflects what was detected: "duplicate" or "clean"
    }));
  }, [results, appliedActions]);

  // Handle download ALL records (including removed duplicates)
  const handleDownloadAll = () => {
    if (onDownloadAll) {
      onDownloadAll(getAllResultsForDownload());
    }
  };

  // Handle download CLEANED records only (kept records)
  const handleDownloadCleaned = () => {
    if (onDownloadCleaned) {
      onDownloadCleaned(getFilteredResults());
    }
  };

  // Handle continue to stage 2
  const handleContinueToStage2 = () => {
    if (onContinueToStage2) {
      onContinueToStage2(getFilteredResults());
    }
  };

  // Filter results based on deduplication status
  const filteredResults = useMemo(() => {
    return results.filter((r) => {
      if (filter === 'all') return true;
      if (filter === 'duplicates') return r.deduplication?.is_duplicate === true;
      if (filter === 'unique') return r.deduplication?.is_duplicate === false || !r.deduplication;
      return true;
    });
  }, [results, filter]);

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

  // Find the duplicate group for a record
  const findDuplicateGroup = (recordId: string): DuplicateGroup | undefined => {
    return duplicate_groups?.find(
      (g) => g.original_id === recordId || g.duplicate_ids.includes(recordId)
    );
  };

  // Get the original record for a duplicate
  const getOriginalRecord = (duplicateOf: string): RecordResult | undefined => {
    return results.find((r) => r.id === duplicateOf);
  };

  return (
    <div>
      {/* Stats Overview for Deduplication */}
      <div className="card">
        <h2 className="card-header">Stage 1: Deduplication Summary</h2>
        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-value">{stats.records_processed}</div>
            <div className="stat-label">Total Records</div>
          </div>
          <div className="stat-card success">
            <div className="stat-value">{changesSummary.toKeep}</div>
            <div className="stat-label">Records to Keep</div>
          </div>
          <div className="stat-card warning">
            <div className="stat-value">{changesSummary.toRemove}</div>
            <div className="stat-label">Records to Remove</div>
          </div>
          <div className="stat-card">
            <div className="stat-value">{stats.duplicate_groups || 0}</div>
            <div className="stat-label">Duplicate Groups</div>
          </div>
          {stats.dedup_method && (
            <div className="stat-card">
              <div className="stat-value" style={{ fontSize: '1rem', textTransform: 'capitalize' }}>
                {stats.dedup_method}
              </div>
              <div className="stat-label">Method Used</div>
            </div>
          )}
        </div>
      </div>

      {/* Deduplication Results Table */}
      <div className="card">
        <div className="results-header">
          <h2 className="card-header" style={{ margin: 0 }}>
            Deduplication Results ({filteredResults.length})
          </h2>
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <select
              className="form-select"
              style={{ width: 'auto' }}
              value={filter}
              onChange={(e) => handleFilterChange(e.target.value)}
            >
              <option value="all">All Records</option>
              <option value="unique">Unique Only</option>
              <option value="duplicates">Duplicates Only</option>
            </select>
            {hasPendingChanges && (
              <button
                className="btn"
                onClick={handleApplyChanges}
                style={{
                  background: '#f59e0b',
                  color: 'white',
                  fontWeight: 600,
                }}
              >
                Apply Changes
              </button>
            )}
            {onDownloadCleaned && (
              <button
                className="btn btn-secondary"
                onClick={handleDownloadCleaned}
                title={`Download ${changesSummary.toKeep} cleaned records (duplicates removed)`}
              >
                Download Cleaned ({changesSummary.toKeep})
              </button>
            )}
            {onDownloadAll && (
              <button
                className="btn"
                onClick={handleDownloadAll}
                title={`Download all ${results.length} records with status`}
                style={{ background: '#6b7280', color: 'white' }}
              >
                Download All ({results.length})
              </button>
            )}
            {onDownloadReport && (
              <button
                className="btn btn-secondary"
                onClick={onDownloadReport}
                title="Download deduplication report as PDF"
              >
                Download Report
              </button>
            )}
            {onContinueToStage2 && (
              <button
                className="btn btn-primary"
                onClick={handleContinueToStage2}
                title={`Continue with ${changesSummary.toKeep} records`}
              >
                Remove Duplicates and Continue to Stage 2 ({changesSummary.toKeep}) →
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
                    <th style={{ width: '100px' }}>Status</th>
                    <th style={{ width: '110px' }}>Action</th>
                    <th style={{ width: '40px' }}></th>
                  </tr>
                </thead>
                <tbody>
                  {paginatedResults.map((result) => {
                    const isDuplicate = result.deduplication?.is_duplicate === true;
                    const duplicateOf = result.deduplication?.duplicate_of;
                    const currentAction = recordActions[result.id] || 'KEEP';
                    const isChanged = recordActions[result.id] !== appliedActions[result.id];

                    return (
                      <>
                        <tr
                          key={result.id}
                          onClick={() => toggleRow(result.id)}
                          style={{
                            cursor: 'pointer',
                            backgroundColor: currentAction === 'REMOVE'
                              ? 'rgba(239, 68, 68, 0.1)'
                              : isDuplicate
                                ? 'rgba(251, 191, 36, 0.1)'
                                : undefined,
                          }}
                        >
                          <td>{result.id}</td>
                          <td>
                            <div
                              style={{
                                maxWidth: '350px',
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                                whiteSpace: 'nowrap',
                                textDecoration: currentAction === 'REMOVE' ? 'line-through' : undefined,
                                opacity: currentAction === 'REMOVE' ? 0.6 : 1,
                              }}
                            >
                              {result.original_text}
                            </div>
                          </td>
                          <td>
                            {isDuplicate ? (
                              <span
                                style={{
                                  padding: '0.125rem 0.5rem',
                                  borderRadius: '9999px',
                                  fontSize: '0.75rem',
                                  fontWeight: 500,
                                  color: '#92400e',
                                  background: '#fef3c7',
                                }}
                              >
                                Duplicate
                              </span>
                            ) : (
                              <span
                                style={{
                                  padding: '0.125rem 0.5rem',
                                  borderRadius: '9999px',
                                  fontSize: '0.75rem',
                                  fontWeight: 500,
                                  color: '#166534',
                                  background: '#dcfce7',
                                }}
                              >
                                Unique
                              </span>
                            )}
                          </td>
                          <td onClick={(e) => e.stopPropagation()}>
                            <select
                              className="form-select"
                              value={currentAction}
                              onChange={(e) => handleActionChange(result.id, e.target.value as DeduplicationAction)}
                              style={{
                                padding: '0.25rem 0.5rem',
                                fontSize: '0.75rem',
                                fontWeight: 600,
                                color: currentAction === 'REMOVE' ? '#dc2626' : '#16a34a',
                                background: currentAction === 'REMOVE' ? '#fef2f2' : '#f0fdf4',
                                border: isChanged ? '2px solid #f59e0b' : '1px solid var(--border-color)',
                                borderRadius: '4px',
                                cursor: 'pointer',
                                width: '90px',
                              }}
                            >
                              <option value="KEEP">KEEP</option>
                              <option value="REMOVE">REMOVE</option>
                            </select>
                          </td>
                          <td>{expandedRow === result.id ? '▲' : '▼'}</td>
                        </tr>
                        {expandedRow === result.id && (
                          <tr key={`${result.id}-expanded`}>
                            <td colSpan={5} style={{ background: 'var(--bg-color)' }}>
                              <DeduplicationRecordDetails
                                result={result}
                                originalRecord={duplicateOf ? getOriginalRecord(duplicateOf) : undefined}
                                duplicateGroup={findDuplicateGroup(result.id)}
                              />
                            </td>
                          </tr>
                        )}
                      </>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination Controls */}
            <div className="pagination">
              <div className="pagination-info">
                Showing {startIndex + 1}-{Math.min(endIndex, filteredResults.length)} of{' '}
                {filteredResults.length} records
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
    </div>
  );
}

interface DeduplicationRecordDetailsProps {
  result: RecordResult;
  originalRecord?: RecordResult;
  duplicateGroup?: DuplicateGroup;
}

function DeduplicationRecordDetails({
  result,
  originalRecord,
  duplicateGroup,
}: DeduplicationRecordDetailsProps) {
  const isDuplicate = result.deduplication?.is_duplicate === true;

  return (
    <div style={{ padding: '1rem' }}>
      {/* Current Record Text */}
      <div style={{ marginBottom: '1rem' }}>
        <h4
          style={{
            fontSize: '0.75rem',
            fontWeight: 600,
            marginBottom: '0.5rem',
            color: 'var(--text-secondary)',
          }}
        >
          RECORD TEXT
        </h4>
        <div className="text-preview">{result.original_text}</div>
      </div>

      {/* If duplicate, show the original record */}
      {isDuplicate && originalRecord && (
        <div style={{ marginBottom: '1rem' }}>
          <h4
            style={{
              fontSize: '0.75rem',
              fontWeight: 600,
              marginBottom: '0.5rem',
              color: 'var(--text-secondary)',
            }}
          >
            DUPLICATED BY (Record #{originalRecord.id})
          </h4>
          <div
            className="text-preview"
            style={{
              background: '#fef3c7',
              border: '1px solid #fbbf24',
            }}
          >
            {originalRecord.original_text}
          </div>
        </div>
      )}

      {/* Deduplication Info */}
      {result.deduplication && (
        <div
          style={{
            display: 'flex',
            gap: '1rem',
            flexWrap: 'wrap',
            marginTop: '0.5rem',
          }}
        >
          {result.occurrence_count != null && (
            <div
              style={{
                padding: '0.5rem 1rem',
                background: 'white',
                borderRadius: '4px',
                fontSize: '0.8125rem',
              }}
            >
              <span style={{ color: 'var(--text-secondary)', marginRight: '0.5rem' }}>
                Occurrence:
              </span>
              <strong>#{result.occurrence_count}</strong>
            </div>
          )}

          {result.similarity_score != null && (
              <div
                style={{
                  padding: '0.5rem 1rem',
                  background: 'white',
                  borderRadius: '4px',
                  fontSize: '0.8125rem',
                }}
              >
                <span style={{ color: 'var(--text-secondary)', marginRight: '0.5rem' }}>
                  Similarity:
                </span>
                <strong>{(result.similarity_score * 100).toFixed(1)}%</strong>
              </div>
            )}

          {duplicateGroup && (
            <div
              style={{
                padding: '0.5rem 1rem',
                background: 'white',
                borderRadius: '4px',
                fontSize: '0.8125rem',
              }}
            >
              <span style={{ color: 'var(--text-secondary)', marginRight: '0.5rem' }}>
                Group Size:
              </span>
              <strong>{duplicateGroup.count} records</strong>
            </div>
          )}
        </div>
      )}

      {/* Show all duplicates in the group if this is the original */}
      {!isDuplicate && duplicateGroup && duplicateGroup.duplicate_ids.length > 0 && (
        <div style={{ marginTop: '1rem' }}>
          <h4
            style={{
              fontSize: '0.75rem',
              fontWeight: 600,
              marginBottom: '0.5rem',
              color: 'var(--text-secondary)',
            }}
          >
            DUPLICATES OF THIS RECORD ({duplicateGroup.duplicate_ids.length})
          </h4>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
            {duplicateGroup.duplicate_ids.map((dupId) => (
              <span
                key={dupId}
                style={{
                  padding: '0.25rem 0.5rem',
                  borderRadius: '4px',
                  fontSize: '0.75rem',
                  fontWeight: 500,
                  color: '#92400e',
                  background: '#fef3c7',
                }}
              >
                Record #{dupId}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
