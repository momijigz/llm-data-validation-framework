import { useRef, useState } from 'react';
import FileUpload from './components/FileUpload';
import ConfigForm from './components/ConfigForm';
import ResultsDisplay from './components/ResultsDisplay';
import ProgressBar, { ProgressStep } from './components/ProgressBar';
import DeduplicationResultsTable from './components/DeduplicationResultsTable';
import LogPanel from './components/LogPanel';
import { PIIConfig, ProcessingResponse, ProcessingProgress, RecordResult, LogEntry, DEFAULT_CONFIG } from './types';
import { processJSONLFileWithProgress, generatePDFReport } from './api';
import { ToastContainer, toast } from 'react-toastify';
import 'react-toastify/dist/ReactToastify.css';

type WorkflowStage = 'initial' | 'stage1_complete' | 'stage2_ready' | 'stage2_complete';

function App() {
  const [config, setConfig] = useState<PIIConfig>(DEFAULT_CONFIG);
  const [file, setFile] = useState<File | null>(null);
  const [results, setResults] = useState<ProcessingResponse | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processedPreset, setProcessedPreset] = useState<string | null>(null);
  const [progress, setProgress] = useState<ProcessingProgress | null>(null);
  const [isReviewComplete, setIsReviewComplete] = useState(false);

  // Stage tracking
  const [workflowStage, setWorkflowStage] = useState<WorkflowStage>('initial');
  const [stage1Results, setStage1Results] = useState<ProcessingResponse | null>(null);
  const [deduplicatedResults, setDeduplicatedResults] = useState<RecordResult[] | null>(null);

  // Persistent deduplication summary — survives file changes, cleared only on Reset
  const [dedupSummary, setDedupSummary] = useState<{
    recordsProcessed: number;
    recordsDeduplicated: number;
    uniqueRecords: number;
    dedupMethod?: string;
  } | null>(null);

  // Log entries
  const [logs, setLogs] = useState<LogEntry[]>([]);

  // AbortController for in-flight pipeline runs — Reset cancels via this
  const abortRef = useRef<AbortController | null>(null);

  // Accordion collapse state
  const [stage1Collapsed, setStage1Collapsed] = useState(false);
  const [stage2Collapsed, setStage2Collapsed] = useState(false);

  // Check if Stage 2 should be locked (locked until user clicks "Continue to Stage 2")
  const isStage2Locked = config.deduplication.enabled && (workflowStage === 'initial' || workflowStage === 'stage1_complete');

  // Check if stages are complete
  const isStage1Complete = config.deduplication.enabled && (workflowStage === 'stage1_complete' || workflowStage === 'stage2_ready' || workflowStage === 'stage2_complete');
  const isStage2Complete = workflowStage === 'stage2_complete';

  // Compute current progress step
  const getProgressStep = (): ProgressStep => {
    if (results && isReviewComplete) return 'complete';
    if (results || workflowStage === 'stage1_complete') return 'review';
    if (isProcessing) return 'processing';
    if (file) return 'ready';
    return 'select';
  };

  const handleMarkReviewComplete = () => {
    setIsReviewComplete(true);
  };

  const handleReset = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsProcessing(false);
    setProgress(null);
    setResults(null);
    setStage1Results(null);
    setDeduplicatedResults(null);
    setDedupSummary(null);
    setProcessedPreset(null);
    setIsReviewComplete(false);
    setWorkflowStage('initial');
    setStage1Collapsed(false);
    setStage2Collapsed(false);
    setLogs([]);
  };

  const handleFileSelect = (selectedFile: File) => {
    setFile(selectedFile);
    setResults(null);
    setStage1Results(null);
    setDeduplicatedResults(null);
    setIsReviewComplete(false);
    setWorkflowStage('initial');
    setStage1Collapsed(false);
    setStage2Collapsed(false);
  };

  const handleFileClear = () => {
    setFile(null);
    setResults(null);
    setStage1Results(null);
    setDeduplicatedResults(null);
    setIsReviewComplete(false);
    setWorkflowStage('initial');
    setStage1Collapsed(false);
    setStage2Collapsed(false);
  };

  const handleConfigChange = (newConfig: PIIConfig) => {
    setConfig(newConfig);

    // Determine what changed: Stage 1 (deduplication) or Stage 2 (PII/toxicity)
    const stage1Changed = JSON.stringify(newConfig.deduplication) !== JSON.stringify(config.deduplication);
    const stage2Changed =
      newConfig.pii_enabled !== config.pii_enabled ||
      JSON.stringify(newConfig.toxicity) !== JSON.stringify(config.toxicity) ||
      newConfig.detector_type !== config.detector_type ||
      newConfig.min_confidence !== config.min_confidence ||
      JSON.stringify(newConfig.enabled_types) !== JSON.stringify(config.enabled_types) ||
      JSON.stringify(newConfig.anonymization) !== JSON.stringify(config.anonymization) ||
      JSON.stringify(newConfig.action_policy) !== JSON.stringify(config.action_policy);

    // Auto-reset if config changed after processing
    const needsReset =
      (stage1Changed && stage1Results && (workflowStage === 'stage1_complete' || workflowStage === 'stage2_ready' || workflowStage === 'stage2_complete')) ||
      (stage2Changed && results && workflowStage === 'stage2_complete');

    if (needsReset && file) {
      setResults(null);
      setStage1Results(null);
      setDeduplicatedResults(null);
      setProcessedPreset(null);
      setIsReviewComplete(false);
      setWorkflowStage('initial');
      setStage1Collapsed(false);
      setStage2Collapsed(false);

      if (stage1Changed) {
        toast.warn('Deduplication settings changed. The pipeline has been reset. Please re-run the pipeline with the new configuration.');
      } else {
        toast.warn('PII/Toxicity settings changed. The pipeline has been reset. Please re-run the pipeline with the new configuration.');
      }
    }
  };

  const parseErrorMessage = (message: string): { title: string; message: string } => {
    if (message.includes('requires additional dependencies')) {
      return { title: 'Model Not Installed', message };
    }
    if (message.includes('Failed to initialize detector')) {
      if (message.toLowerCase().includes('auth') || message.toLowerCase().includes('token') || message.toLowerCase().includes('api key')) {
        return { title: 'Authentication Failed', message };
      }
      return { title: 'Model Initialization Failed', message };
    }
    return { title: 'Processing Failed', message };
  };

  // Process Stage 1 only (deduplication)
  const handleProcessStage1 = async () => {
    if (!file) {
      toast.warn('Please select a file first.');
      return;
    }

    setIsProcessing(true);
    setProgress(null);
    setLogs([]);

    // Create a config that only has deduplication enabled
    const stage1Config: PIIConfig = {
      ...config,
      pii_enabled: false,
      toxicity: { ...config.toxicity, enabled: false },
    };

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await processJSONLFileWithProgress(file, stage1Config, {
        onLog: (log) => setLogs((prev) => [...prev, log]),
        onProgress: (progressData) => {
          if (controller.signal.aborted) return;
          setProgress({ processed: progressData.processed, total: progressData.total, stage: 'deduplication' });
        },
        onComplete: (response) => {
          if (controller.signal.aborted) return;
          setStage1Results(response);
          setDedupSummary({
            recordsProcessed: response.stats.records_processed,
            recordsDeduplicated: response.stats.records_deduplicated ?? 0,
            uniqueRecords: response.stats.records_processed - (response.stats.records_deduplicated ?? 0),
            dedupMethod: response.stats.dedup_method,
          });
          setIsProcessing(false);
          setProgress(null);
          setWorkflowStage('stage1_complete');
          setStage1Collapsed(true); // Auto-collapse Stage 1 when complete

          toast.success(
            `Deduplication complete. Found ${response.stats.records_deduplicated || 0} duplicates in ${response.stats.records_processed} records.`
          );
        },
        onError: (errorMessage) => {
          if (controller.signal.aborted) return;
          const { title, message } = parseErrorMessage(errorMessage);
          toast.error(`${title}: ${message}`, { autoClose: 8000 });
          setIsProcessing(false);
          setProgress(null);
        },
      }, controller.signal);
    } catch (err) {
      if (controller.signal.aborted) return;
      const message = err instanceof Error ? err.message : 'An unexpected error occurred';
      toast.error(message, { autoClose: 8000 });
      setIsProcessing(false);
      setProgress(null);
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  };

  // Process Stage 2 (PII + Toxicity) - uses deduplicated data from Stage 1
  const handleProcessStage2 = async () => {
    if (!file) {
      toast.warn('Please select a file first.');
      return;
    }

    // Build a filtered file from user-reviewed dedup results (duplicates removed)
    let stage2File: File = file;
    const stage2Config = { ...config };

    if (deduplicatedResults && deduplicatedResults.length > 0) {
      // Reconstruct JSONL from kept records only
      const filteredLines = deduplicatedResults.map((r) =>
        JSON.stringify({ id: r.id, text: r.original_text })
      );
      const blob = new Blob([filteredLines.join('\n')], { type: 'application/x-ndjson' });
      stage2File = new File([blob], file.name, { type: 'application/x-ndjson' });

      // Disable deduplication for Stage 2 since it's already done
      stage2Config.deduplication = { ...config.deduplication, enabled: false };
    }

    setIsProcessing(true);
    setProgress(null);
    setLogs([]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await processJSONLFileWithProgress(stage2File, stage2Config, {
        onLog: (log) => setLogs((prev) => [...prev, log]),
        onProgress: (progressData) => {
          if (controller.signal.aborted) return;
          setProgress(progressData);
        },
        onComplete: (response) => {
          if (controller.signal.aborted) return;
          setResults(response);
          setProcessedPreset(config.preset);
          setIsProcessing(false);
          setProgress(null);
          setWorkflowStage('stage2_complete');
          setStage2Collapsed(true); // Auto-collapse Stage 2 when complete

          // Build success message based on what was enabled
          const stage2 = response.results.filter(r => r.deduplication?.is_duplicate !== true);
          const cleanRecs = stage2.filter(r =>
            (r.pii_status === 'clean' || !config.pii_enabled) &&
            (r.toxic_status === 'clean' || !config.toxicity.enabled)
          ).length;
          const parts: string[] = [`Processed ${response.stats.records_processed} records. ${cleanRecs} clean.`];
          if (config.pii_enabled) {
            const piiRecs = stage2.filter(r => r.pii_count && r.pii_count > 0).length;
            parts.push(`${piiRecs} with PII.`);
          }
          if (config.toxicity.enabled && response.stats.records_with_toxicity) {
            parts.push(`${response.stats.records_with_toxicity} toxic.`);
          }

          toast.success(parts.join(' '));
        },
        onError: (errorMessage) => {
          if (controller.signal.aborted) return;
          const { title, message } = parseErrorMessage(errorMessage);
          toast.error(`${title}: ${message}`, { autoClose: 8000 });
          setIsProcessing(false);
          setProgress(null);
        },
      }, controller.signal);
    } catch (err) {
      if (controller.signal.aborted) return;
      const message = err instanceof Error ? err.message : 'An unexpected error occurred';
      toast.error(message, { autoClose: 8000 });
      setIsProcessing(false);
      setProgress(null);
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  };

  // Handle process button click based on current stage
  const handleProcess = async () => {
    if (config.deduplication.enabled && workflowStage === 'initial') {
      // Stage 1: Run deduplication first
      await handleProcessStage1();
    } else if (workflowStage === 'stage2_ready' || !config.deduplication.enabled) {
      // Either dedup is disabled (skip to Stage 2) or we're continuing from Stage 1
      await handleProcessStage2();
    }
  };

  // Strip stage 2 fields from deduplication report records for download
  const stripStage2Fields = (r: RecordResult): Record<string, unknown> => {
    const { cleaned_text, pii_status, toxic_status, pii_entities, pii_count, toxicity, duplicate_group_id, ...rest } = r;
    return rest;
  };

  // Download ALL records (including duplicates marked as remove)
  const handleDownloadAll = (allResults: RecordResult[]) => {
    const content = allResults.map((r) => JSON.stringify(stripStage2Fields(r))).join('\n');
    const blob = new Blob([content], { type: 'application/x-ndjson' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'dedup_all_records.jsonl';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    const keptCount = allResults.filter((r) => r.action === 'pass').length;
    const removedCount = allResults.filter((r) => r.action === 'remove').length;
    toast.success(`Downloaded all ${allResults.length} records (${keptCount} kept, ${removedCount} duplicates).`);
  };

  // Download CLEANED records only (duplicates removed)
  const handleDownloadCleaned = (cleanedResults: RecordResult[]) => {
    const content = cleanedResults.map((r) => JSON.stringify(stripStage2Fields(r))).join('\n');
    const blob = new Blob([content], { type: 'application/x-ndjson' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'dedup_cleaned_records.jsonl';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success(`Downloaded ${cleanedResults.length} cleaned records (duplicates removed).`);
  };

  // Continue to Stage 2 after Stage 1 complete
  const handleContinueToStage2 = (filteredResults: RecordResult[]) => {
    const removedCount = stage1Results ? stage1Results.results.length - filteredResults.length : 0;
    const now = Date.now();

    setLogs((prev) => [
      ...prev,
      { level: 'success', message: `Stage 1 complete — ${stage1Results?.results.length ?? 0} records processed`, timestamp: now },
      { level: 'info', message: `Removed ${removedCount} duplicate(s), keeping ${filteredResults.length} unique record(s)`, timestamp: now + 1 },
      { level: 'info', message: 'Preparing Stage 2: PII & Toxicity detection...', timestamp: now + 2 },
    ]);

    setDeduplicatedResults(filteredResults);
    setWorkflowStage('stage2_ready');
    toast.info(`${filteredResults.length} records ready for PII & Toxicity detection.`);
  };

  // Get button text based on current stage
  const getProcessButtonText = () => {
    if (isProcessing) {
      return (
        <>
          <span className="spinner" />
          Processing...
        </>
      );
    }
    if (config.deduplication.enabled && workflowStage === 'initial') {
      return 'Run Stage 1: Deduplication';
    }
    if (workflowStage === 'stage2_ready') {
      return 'Run Stage 2: PII + Toxicity';
    }
    return 'Process File';
  };

  // Check if process button should be disabled
  const isProcessDisabled = () => {
    if (!file || isProcessing) return true;
    if (workflowStage === 'stage1_complete') return true; // Must use continue button
    if (config.deduplication.enabled && workflowStage === 'initial') {
      return false; // Can run Stage 1
    }
    if (workflowStage === 'stage2_ready') {
      return !config.pii_enabled && !config.toxicity.enabled; // Can run Stage 2 if something enabled
    }
    // For Stage 2 or when dedup is disabled
    return !config.pii_enabled && !config.toxicity.enabled;
  };

  return (
    <div className="app-container">
      <ToastContainer
        position="top-right"
        autoClose={5000}
        hideProgressBar={false}
        newestOnTop
        closeOnClick
        pauseOnFocusLoss
        draggable
        pauseOnHover
        theme="colored"
      />

      {/* Reset Confirmation Dialog */}
      <header className="app-header">
        <h1>LLM Training Data Quality Validation</h1>
        <p>Upload a JSONL file to deduplicate and detect/sanitize personally identifiable information and toxicity </p>
      </header>

      <ProgressBar
        currentStep={getProgressStep()}
        progress={progress}
        stageConfig={{
          deduplicationEnabled: config.deduplication.enabled,
          piiToxicityEnabled: config.pii_enabled || config.toxicity.enabled,
        }}
        stage1Complete={workflowStage === 'stage1_complete' || workflowStage === 'stage2_ready' || workflowStage === 'stage2_complete'}
      />

      {(isProcessing || logs.length > 0) && (
        <LogPanel logs={logs} isProcessing={isProcessing} />
      )}

      <div className="main-content">
        <aside>
          <div className="card">
            <h2 className="card-header">Upload File</h2>
            <FileUpload
              onFileSelect={handleFileSelect}
              onFileClear={handleFileClear}
              file={file}
            />
          </div>

          {/* Stage 1: Deduplication */}
          <div
            className="card"
            style={{
              border: config.deduplication.enabled ? '2px solid #fbbf24' : '1px solid var(--border-color)',
              background: config.deduplication.enabled ? 'linear-gradient(to bottom, #fffbeb, white)' : undefined,
            }}
          >
            <div
              style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: isStage1Complete ? 'pointer' : 'default' }}
              onClick={() => isStage1Complete && setStage1Collapsed(!stage1Collapsed)}
            >
              <span
                style={{
                  width: '24px',
                  height: '24px',
                  borderRadius: '50%',
                  background: config.deduplication.enabled ? '#fbbf24' : '#9ca3af',
                  color: 'white',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '0.75rem',
                  fontWeight: 700,
                }}
              >
                1
              </span>
              <h2 className="card-header" style={{ margin: 0 }}>Stage 1: Deduplication</h2>
              {!config.deduplication.enabled && (
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginLeft: 'auto' }}>
                  (Skipped)
                </span>
              )}
              {isStage1Complete && (
                <span style={{ fontSize: '0.7rem', color: '#16a34a', marginLeft: 'auto', fontWeight: 500, display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                  ✓ Complete
                  <span style={{ fontSize: '0.8rem', transform: stage1Collapsed ? 'rotate(-90deg)' : 'rotate(0deg)', transition: 'transform 0.2s' }}>▼</span>
                </span>
              )}
            </div>
            {!stage1Collapsed && (
              <div style={{ position: 'relative' }}>
                {workflowStage !== 'initial' && (
                  <div
                    onClick={() => toast.warn('Reset the pipeline before changing deduplication settings.')}
                    style={{
                      position: 'absolute',
                      inset: 0,
                      zIndex: 10,
                      cursor: 'not-allowed',
                    }}
                  />
                )}
                <ConfigForm
                  config={config}
                  onChange={handleConfigChange}
                  stage="deduplication"
                  disabled={workflowStage !== 'initial'}
                />
              </div>
            )}
          </div>

          {/* Stage 2: PII & Content Moderation */}
          <div
            className="card"
            style={{
              border: isStage2Locked
                ? '1px solid var(--border-color)'
                : (config.pii_enabled || config.toxicity.enabled) ? '2px solid #3b82f6' : '1px solid var(--border-color)',
              background: isStage2Locked
                ? 'linear-gradient(to bottom, #f1f5f9, #f8fafc)'
                : (config.pii_enabled || config.toxicity.enabled) ? 'linear-gradient(to bottom, #eff6ff, white)' : undefined,
              opacity: isStage2Locked ? 0.7 : 1,
            }}
          >
            <div
              style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: isStage2Complete ? 'pointer' : 'default' }}
              onClick={() => isStage2Complete && setStage2Collapsed(!stage2Collapsed)}
            >
              <span
                style={{
                  width: '24px',
                  height: '24px',
                  borderRadius: '50%',
                  background: isStage2Locked ? '#9ca3af' : (config.pii_enabled || config.toxicity.enabled) ? '#3b82f6' : '#9ca3af',
                  color: 'white',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '0.75rem',
                  fontWeight: 700,
                }}
              >
                {isStage2Locked ? '🔒' : '2'}
              </span>
              <h2 className="card-header" style={{ margin: 0 }}>Stage 2: PII & Toxicity</h2>
              {isStage2Locked && (
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginLeft: 'auto' }}>
                  (Locked - Complete Stage 1 first)
                </span>
              )}
              {isStage2Complete && (
                <span style={{ fontSize: '0.7rem', color: '#16a34a', marginLeft: 'auto', fontWeight: 500, display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                  ✓ Complete
                  <span style={{ fontSize: '0.8rem', transform: stage2Collapsed ? 'rotate(-90deg)' : 'rotate(0deg)', transition: 'transform 0.2s' }}>▼</span>
                </span>
              )}
            </div>
            {isStage2Locked ? (
              <div style={{
                padding: '1rem',
                textAlign: 'center',
                color: 'var(--text-secondary)',
                fontSize: '0.875rem'
              }}>
                {workflowStage === 'stage1_complete'
                  ? 'Click "Continue to Stage 2" in the results to unlock this stage'
                  : 'Complete Stage 1 (Deduplication) to unlock this stage OR un-select Deduplication to enable Stage 2'}
              </div>
            ) : !stage2Collapsed && (
              <div style={{ position: 'relative' }}>
                {workflowStage === 'stage2_complete' && (
                  <div
                    onClick={() => toast.warn('Reset the pipeline before changing PII/Toxicity settings.')}
                    style={{
                      position: 'absolute',
                      inset: 0,
                      zIndex: 10,
                      cursor: 'not-allowed',
                    }}
                  />
                )}
                <ConfigForm
                  config={config}
                  onChange={handleConfigChange}
                  stage="pii_toxicity"
                  disabled={workflowStage === 'stage2_complete'}
                />
              </div>
            )}
          </div>

          {/* Process Button - show for initial, stage2_ready, or when dedup disabled (but not after complete) */}
          {workflowStage !== 'stage2_complete' && workflowStage !== 'stage1_complete' && (
            <div className="process-button-wrapper" title={
              isProcessDisabled() && !isProcessing && file
                ? 'Please enable at least one option in Stage 2'
                : undefined
            }>
              <button
                className="btn btn-primary btn-full"
                onClick={handleProcess}
                disabled={isProcessDisabled()}
              >
                {getProcessButtonText()}
              </button>
            </div>
          )}

          {/* Reset Button - show when processing or any stage is complete */}
          {(isProcessing || isStage1Complete || isStage2Complete) && (
            <button
              className="btn btn-full"
              onClick={handleReset}
              style={{
                backgroundColor: '#dc2626',
                color: 'white',
                border: 'none',
                marginTop: '1rem',
              }}
            >
              {isProcessing ? 'Stop & Reset Pipeline' : 'Reset Pipeline'}
            </button>
          )}
        </aside>

        <main>
          {/* Stage 1 Complete - Show options */}
          {workflowStage === 'stage1_complete' && stage1Results && (
            <DeduplicationResultsTable
              response={stage1Results}
              onContinueToStage2={handleContinueToStage2}
              onDownloadAll={handleDownloadAll}
              onDownloadCleaned={handleDownloadCleaned}
              onDownloadReport={() => generatePDFReport(stage1Results, null, dedupSummary)}
            />
          )}

          {/* Stage 2 Ready - Transition screen */}
          {workflowStage === 'stage2_ready' && !isProcessing && (
            <div className="card">
              <div style={{ textAlign: 'center', padding: '2rem 1rem' }}>
                <div style={{
                  width: '56px',
                  height: '56px',
                  borderRadius: '50%',
                  background: '#dcfce7',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  margin: '0 auto 1rem',
                  fontSize: '1.5rem',
                }}>
                  &#10003;
                </div>
                <h3 style={{ margin: '0 0 0.5rem', fontSize: '1.125rem' }}>Stage 1 Complete</h3>
                <p style={{ color: 'var(--text-secondary)', margin: '0 0 1.5rem', fontSize: '0.875rem' }}>
                  {deduplicatedResults?.length ?? 0} records ready for PII & Toxicity detection.
                  {stage1Results && (
                    <> {stage1Results.results.length - (deduplicatedResults?.length ?? 0)} duplicate(s) removed.</>
                  )}
                </p>

                <div style={{
                  display: 'flex',
                  justifyContent: 'center',
                  gap: '1.5rem',
                  marginBottom: '1.5rem',
                }}>
                  <div style={{
                    padding: '0.75rem 1.25rem',
                    background: '#f0fdf4',
                    borderRadius: '8px',
                    border: '1px solid #bbf7d0',
                  }}>
                    <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#166534' }}>
                      {deduplicatedResults?.length ?? 0}
                    </div>
                    <div style={{ fontSize: '0.75rem', color: '#166534' }}>Records Kept</div>
                  </div>
                  <div style={{
                    padding: '0.75rem 1.25rem',
                    background: '#fef2f2',
                    borderRadius: '8px',
                    border: '1px solid #fecaca',
                  }}>
                    <div style={{ fontSize: '1.25rem', fontWeight: 700, color: '#991b1b' }}>
                      {stage1Results ? stage1Results.results.length - (deduplicatedResults?.length ?? 0) : 0}
                    </div>
                    <div style={{ fontSize: '0.75rem', color: '#991b1b' }}>Duplicates Removed</div>
                  </div>
                </div>

                <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', margin: 0 }}>
                  Configure Stage 2 settings in the sidebar, then click <strong>"Run Stage 2: PII + Toxicity"</strong> to continue.
                </p>
              </div>
            </div>
          )}

          {/* Persistent deduplication summary — shown once Stage 1 runs, stays until Reset */}
          {dedupSummary && workflowStage === 'stage2_complete' && (
            <div style={{
              background: 'linear-gradient(135deg, #faf5ff, #f5f3ff)',
              border: '1px solid #c4b5fd',
              borderRadius: '10px',
              padding: '0.85rem 1.25rem',
              marginBottom: '1rem',
              display: 'flex',
              alignItems: 'center',
              gap: '1.5rem',
              flexWrap: 'wrap',
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexShrink: 0 }}>
                <span style={{
                  width: '28px', height: '28px', borderRadius: '50%',
                  background: '#7c3aed', color: 'white',
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  fontSize: '0.75rem', fontWeight: 700,
                }}>1</span>
                <span style={{ fontWeight: 600, fontSize: '0.875rem', color: '#5b21b6' }}>
                  Stage 1 — Deduplication
                </span>
                {dedupSummary.dedupMethod && (
                  <span style={{
                    fontSize: '0.7rem', background: '#ede9fe', color: '#6d28d9',
                    padding: '1px 7px', borderRadius: '999px', fontWeight: 500,
                  }}>
                    {dedupSummary.dedupMethod}
                  </span>
                )}
              </div>
              <div style={{ display: 'flex', gap: '1.25rem', flexWrap: 'wrap', fontSize: '0.825rem' }}>
                <span style={{ color: '#374151' }}>
                  <strong style={{ color: '#1f2937' }}>{dedupSummary.recordsProcessed}</strong>
                  {' '}original entries
                </span>
                <span style={{ color: '#374151' }}>
                  <strong style={{ color: '#dc2626' }}>−{dedupSummary.recordsDeduplicated}</strong>
                  {' '}duplicates removed
                </span>
                <span style={{ color: '#374151' }}>
                  <strong style={{ color: '#16a34a' }}>{dedupSummary.uniqueRecords}</strong>
                  {' '}unique records forwarded to Stage 2
                </span>
              </div>
            </div>
          )}

          {/* Stage 2 Complete - Show full results */}
          {results && workflowStage === 'stage2_complete' ? (
            <ResultsDisplay
              response={results}
              preset={processedPreset}
              dedupSummary={dedupSummary}
              onMarkComplete={handleMarkReviewComplete}
              isComplete={isReviewComplete}
              onReset={handleReset}
            />
          ) : !stage1Results && workflowStage !== 'stage2_ready' && (
            <div className="card">
              <div className="empty-state">
                <div className="empty-state-icon">&#128269;</div>
                <h3>No Results Yet</h3>
                <p>Upload a JSONL file and click "Process" to start the pipeline</p>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
