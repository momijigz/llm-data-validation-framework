import axios from 'axios';
import { jsPDF } from 'jspdf';
import { PIIConfig, ProcessingResponse, ProcessingProgress, DefaultAction, LogEntry } from './types';
import { calculateComplianceViolations, Severity } from './config/compliance';

const API_BASE = '/api';

export interface StreamCallbacks {
  onProgress: (progress: ProcessingProgress) => void;
  onComplete: (response: ProcessingResponse) => void;
  onError: (error: string) => void;
  onLog?: (log: LogEntry) => void;
}

export async function processJSONLFileWithProgress(
  file: File,
  config: PIIConfig,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('config', JSON.stringify(config));

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/process/jsonl/stream`, {
      method: 'POST',
      body: formData,
      signal,
    });
  } catch (err) {
    if ((err as Error).name === 'AbortError') return;
    throw err;
  }

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ detail: response.statusText }));
    callbacks.onError(errorData.detail || 'Processing failed');
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    callbacks.onError('Stream not available');
    return;
  }

  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel().catch(() => {});
        return;
      }
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const jsonStr = line.slice(6);
          try {
            const data = JSON.parse(jsonStr);
            if (data.error) {
              callbacks.onError(data.error);
              return;
            }
            if (data.type === 'log' && callbacks.onLog) {
              callbacks.onLog({
                level: data.level || 'info',
                message: data.message || '',
                timestamp: Date.now(),
              });
            } else if (data.type === 'progress') {
              callbacks.onProgress({ processed: data.processed, total: data.total });
            } else if (data.type === 'complete') {
              callbacks.onComplete({
                success: data.success,
                message: data.message,
                stats: data.stats,
                results: data.results,
                config_used: data.config_used,
              });
            }
          } catch {
            // Skip malformed JSON
          }
        }
      }
    }
  } catch (err) {
    if ((err as Error).name === 'AbortError') return;
    throw err;
  }
}

export async function processJSONLFile(
  file: File,
  config: PIIConfig
): Promise<ProcessingResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('config', JSON.stringify(config));

  const response = await axios.post<ProcessingResponse>(
    `${API_BASE}/process/jsonl`,
    formData,
    {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    }
  );

  return response.data;
}

export async function getConfigOptions() {
  const response = await axios.get(`${API_BASE}/config/options`);
  return response.data;
}

export async function healthCheck() {
  const response = await axios.get(`${API_BASE}/health`);
  return response.data;
}

export function generateReport(response: ProcessingResponse, preset: string | null): string {
  const { stats, results } = response;
  const configUsed = response.config_used as { pii_enabled?: boolean; toxicity?: { enabled?: boolean; preset?: string; anonymization_method?: string } };
  const timestamp = new Date().toISOString();
  const stage2Results = results.filter(r => r.deduplication?.is_duplicate !== true);

  let report = `DATA GOVERNANCE REPORT
${'='.repeat(50)}
Generated: ${timestamp}
Preset: ${preset || 'Custom Configuration'}

OVERVIEW
${'-'.repeat(50)}
Total Records Processed: ${stats.records_processed}
Clean Records: ${stage2Results.filter(r =>
    (r.pii_status === 'clean' || !configUsed?.pii_enabled) &&
    (r.toxic_status === 'clean' || !configUsed?.toxicity?.enabled)
  ).length}
Anonymized Records: ${stats.records_anonymized}
Flagged Records: ${stats.records_flagged}
Removed Records: ${stats.records_removed}
`;

  // PII section
  if (configUsed?.pii_enabled) {
    report += `
PII DETECTION
${'-'.repeat(50)}
Records with PII: ${stage2Results.filter(r => r.pii_count && r.pii_count > 0).length}
Total PII Instances: ${stats.pii_detected}
`;
    if (Object.keys(stats.pii_by_type).length > 0) {
      Object.entries(stats.pii_by_type).forEach(([type, count]) => {
        report += `  ${type}: ${count}\n`;
      });
    }
  }

  // Toxicity section
  if (configUsed?.toxicity?.enabled) {
    const toxicRecords = stats.records_with_toxicity ?? 0;
    const toxicDetected = stage2Results.filter(r => r.toxic_status === 'detected').length;
    const toxicClean = stage2Results.filter(r => r.toxic_status === 'clean').length;

    report += `
TOXICITY DETECTION
${'-'.repeat(50)}
Preset: ${configUsed.toxicity.preset || 'N/A'}
Action Method: ${configUsed.toxicity.anonymization_method || 'N/A'}
Toxic Records: ${toxicRecords}
Detected: ${toxicDetected}
Clean: ${toxicClean}
`;
    if (stats.toxicity_by_level && Object.keys(stats.toxicity_by_level).length > 0) {
      report += `\nToxicity by Level:\n`;
      Object.entries(stats.toxicity_by_level).forEach(([level, count]) => {
        report += `  ${level}: ${count}\n`;
      });
    }
  }

  return report;
}

export interface DedupSummary {
  recordsProcessed: number;
  recordsDeduplicated: number;
  uniqueRecords: number;
  dedupMethod?: string;
}

export function generatePDFReport(
  response: ProcessingResponse,
  preset: string | null,
  dedupSummary?: DedupSummary | null,
): void {
  const { stats, results } = response;
  const configUsed = response.config_used as {
    pii_enabled?: boolean;
    detector_type?: string;
    min_confidence?: number;
    anonymization_method?: string;
    anonymization_enabled?: boolean;
    toxicity?: { enabled?: boolean; preset?: string; anonymization_method?: string; device?: string };
    deduplication?: { enabled?: boolean; dedup_type?: string; hash_algorithm?: string; normalization?: string };
  };
  const stage2Results = results.filter(r => r.deduplication?.is_duplicate !== true);
  const timestamp = new Date().toLocaleString();

  const doc = new jsPDF({ unit: 'mm', format: 'a4' });
  const pageW = doc.internal.pageSize.getWidth();
  const margin = 18;
  const contentW = pageW - margin * 2;
  let y = 0;

  const addPage = () => {
    doc.addPage();
    y = margin;
  };

  const checkY = (needed: number) => {
    if (y + needed > doc.internal.pageSize.getHeight() - margin) addPage();
  };

  // Header bar
  doc.setFillColor(30, 64, 175);
  doc.rect(0, 0, pageW, 28, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFontSize(18);
  doc.setFont('helvetica', 'bold');
  doc.text('Data Quality Validation Report', margin, 13);
  doc.setFontSize(9);
  doc.setFont('helvetica', 'normal');
  doc.text(`Generated: ${timestamp}`, margin, 22);
  y = 36;

  // Section helper — accent color matches detector identity
  const sectionTitle = (title: string, rgb: [number, number, number] = [30, 64, 175]) => {
    checkY(14);
    doc.setFillColor(241, 245, 249);
    doc.rect(margin, y, contentW, 8, 'F');
    // left accent bar
    doc.setFillColor(...rgb);
    doc.rect(margin, y, 3, 8, 'F');
    doc.setTextColor(...rgb);
    doc.setFontSize(11);
    doc.setFont('helvetica', 'bold');
    doc.text(title, margin + 6, y + 5.5);
    y += 11;
    doc.setTextColor(30, 30, 30);
  };

  const row = (label: string, value: string | number, indent = 0) => {
    checkY(7);
    doc.setFontSize(9.5);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(80, 80, 80);
    doc.text(String(label), margin + indent, y);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(20, 20, 20);
    doc.text(String(value), margin + indent + 72, y);
    y += 6.5;
  };

  const piiActive = !!configUsed?.pii_enabled;
  const toxActive = !!configUsed?.toxicity?.enabled;
  const stage2Active = piiActive || toxActive;

  // ── Overview ──────────────────────────────────────────────────────────────
  sectionTitle('Overview');
  row('Records Processed', stats.records_processed);
  if (dedupSummary) {
    row('Duplicates Removed (Stage 1)', dedupSummary.recordsDeduplicated);
    row('Records Forwarded to Stage 2', dedupSummary.uniqueRecords);
  }
  if (stage2Active) {
    row('Clean Records', stage2Results.filter(r =>
      (r.pii_status === 'clean' || !piiActive) &&
      (r.toxic_status === 'clean' || !toxActive)
    ).length);
    row('Anonymized Records', stats.records_anonymized);
    row('Flagged Records', stats.records_flagged);
    row('Removed Records', stats.records_removed);
  }
  y += 4;

  // ── Deduplication ─────────────────────────────────────────────────────────
  if (dedupSummary) {
    const dedupColor: [number, number, number] = [109, 40, 217]; // purple
    sectionTitle('Deduplication', dedupColor);
    doc.setFontSize(9);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(100, 100, 100);
    doc.text('Settings', margin + 2, y);
    y += 5.5;
    if (dedupSummary.dedupMethod) {
      row('Preset', dedupSummary.dedupMethod.charAt(0).toUpperCase() + dedupSummary.dedupMethod.slice(1), 4);
    }
    y += 2;
    doc.setFontSize(9);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(100, 100, 100);
    doc.text('Results', margin + 2, y);
    y += 5.5;
    row('Total Records', dedupSummary.recordsProcessed, 4);
    row('Duplicate Records Found', dedupSummary.recordsDeduplicated, 4);
    row('Unique Records Retained', dedupSummary.uniqueRecords, 4);
    y += 4;
  }

  // ── PII Detection ─────────────────────────────────────────────────────────
  if (configUsed?.pii_enabled) {
    const piiColor: [number, number, number] = [30, 64, 175]; // blue
    sectionTitle('PII Detection', piiColor);

    // Settings
    doc.setFontSize(9);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(100, 100, 100);
    doc.text('Settings', margin + 2, y);
    y += 5.5;
    row('Compliance Preset', preset ? preset.toUpperCase() : 'Custom', 4);
    row('Detector Type', configUsed.detector_type || 'cascade_ensemble', 4);
    row('Min Confidence', configUsed.min_confidence !== undefined ? `${(configUsed.min_confidence * 100).toFixed(0)}%` : 'N/A', 4);
    row('Anonymization Method', configUsed.anonymization_method || 'N/A', 4);
    y += 3;

    // Results
    const detectedTypes = Object.keys(stats.pii_by_type);
    doc.setFontSize(9);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(100, 100, 100);
    doc.text('Results', margin + 2, y);
    y += 5.5;
    row('Records Analysed', stage2Results.length, 4);
    row('Records with PII', stage2Results.filter(r => r.pii_count && r.pii_count > 0).length, 4);
    row('Total PII Instances', stats.pii_detected, 4);
    if (detectedTypes.length > 0) {
      y += 2;
      doc.setFontSize(9);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(80, 80, 80);
      doc.text('Breakdown by Type:', margin + 4, y);
      y += 5.5;
      Object.entries(stats.pii_by_type).forEach(([type, count]) => {
        row(type, count, 10);
      });
    }
    y += 4;
  }

  // ── Toxicity Detection ────────────────────────────────────────────────────
  if (configUsed?.toxicity?.enabled) {
    const toxColor: [number, number, number] = [185, 28, 28]; // red
    sectionTitle('Toxicity Detection', toxColor);

    // Settings
    doc.setFontSize(9);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(100, 100, 100);
    doc.text('Settings', margin + 2, y);
    y += 5.5;
    row('Detection Preset', configUsed.toxicity.preset || 'N/A', 4);
    row('Action Method', configUsed.toxicity.anonymization_method || 'N/A', 4);
    row('Device', configUsed.toxicity.device || 'cpu', 4);
    y += 3;

    // Results
    doc.setFontSize(9);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(100, 100, 100);
    doc.text('Results', margin + 2, y);
    y += 5.5;
    row('Records Analysed', stage2Results.length, 4);
    row('Toxic Records', stats.records_with_toxicity ?? 0, 4);
    row('Detected', stage2Results.filter(r => r.toxic_status === 'detected').length, 4);
    row('Clean', stage2Results.filter(r => r.toxic_status === 'clean').length, 4);
    if (stats.toxicity_by_level && Object.keys(stats.toxicity_by_level).length > 0) {
      y += 2;
      doc.setFontSize(9);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(80, 80, 80);
      doc.text('Breakdown by Level:', margin + 4, y);
      y += 5.5;
      Object.entries(stats.toxicity_by_level).forEach(([level, count]) => {
        row(level, count, 10);
      });
    }
    y += 4;
  }

  // ── Compliance Analysis ───────────────────────────────────────────────────
  if (configUsed?.pii_enabled) {
    const complianceResults = calculateComplianceViolations(stats.pii_by_type);
    const filteredCompliance = complianceResults.filter((r) => {
      if (preset === 'gdpr') return r.regulation === 'GDPR';
      if (preset === 'hipaa') return r.regulation === 'HIPAA';
      if (preset === 'ccpa') return r.regulation === 'CCPA';
      return true;
    });

    if (filteredCompliance.length > 0) {
      sectionTitle('Compliance Analysis');

      doc.setFontSize(9);
      doc.setFont('helvetica', 'italic');
      doc.setTextColor(100, 100, 100);
      const note = 'Based on detected PII types, the following regulatory sections may require attention.';
      doc.text(note, margin, y);
      y += 8;

      const severityColors: Record<Severity, [number, number, number]> = {
        high: [220, 38, 38],
        medium: [202, 138, 4],
        low: [22, 163, 74],
      };

      filteredCompliance.forEach((result) => {
        checkY(14);

        // Regulation header row
        const isCompliant = result.compliant;
        const headerBg: [number, number, number] = isCompliant ? [220, 252, 231] : [254, 226, 226];
        const headerText: [number, number, number] = isCompliant ? [22, 101, 52] : [153, 27, 27];

        doc.setFillColor(...headerBg);
        doc.rect(margin, y, contentW, 8, 'F');
        doc.setTextColor(...headerText);
        doc.setFontSize(10);
        doc.setFont('helvetica', 'bold');
        doc.text(result.regulation, margin + 3, y + 5.5);

        const statusLabel = isCompliant
          ? 'No Issues'
          : `${result.totalViolations} Issue${result.totalViolations > 1 ? 's' : ''} (${result.highSeverityCount} high severity)`;
        doc.setFontSize(9);
        doc.text(statusLabel, margin + contentW - 3, y + 5.5, { align: 'right' });
        y += 10;

        if (isCompliant) {
          checkY(7);
          doc.setFontSize(9);
          doc.setFont('helvetica', 'italic');
          doc.setTextColor(80, 120, 80);
          doc.text(`No PII types detected that would trigger ${result.regulation} compliance concerns.`, margin + 4, y);
          y += 8;
        } else {
          result.violations.forEach((v) => {
            checkY(20);
            const [r2, g, b] = severityColors[v.severity];

            // Severity pill
            doc.setFillColor(r2, g, b);
            doc.roundedRect(margin + 4, y, 16, 5, 1, 1, 'F');
            doc.setTextColor(255, 255, 255);
            doc.setFontSize(7);
            doc.setFont('helvetica', 'bold');
            doc.text(v.severity.toUpperCase(), margin + 12, y + 3.5, { align: 'center' });

            // Section + title
            doc.setTextColor(30, 30, 30);
            doc.setFontSize(9);
            doc.setFont('helvetica', 'bold');
            doc.text(`${v.section} — ${v.title}`, margin + 22, y + 3.5);
            y += 7;

            // Description (wrapped)
            doc.setFont('helvetica', 'normal');
            doc.setFontSize(8.5);
            doc.setTextColor(80, 80, 80);
            const descLines = doc.splitTextToSize(v.description, contentW - 10);
            descLines.forEach((line: string) => {
              checkY(6);
              doc.text(line, margin + 6, y);
              y += 5;
            });
            y += 3;
          });
        }
        y += 4;
      });
    }
  }

  // Footer on each page
  const totalPages = (doc as any).internal.getNumberOfPages();
  for (let i = 1; i <= totalPages; i++) {
    doc.setPage(i);
    doc.setFontSize(8);
    doc.setTextColor(150, 150, 150);
    doc.setFont('helvetica', 'normal');
    doc.text(`Page ${i} of ${totalPages}`, pageW / 2, doc.internal.pageSize.getHeight() - 8, { align: 'center' });
  }

  doc.save('data_governance_report.pdf');
}

export function downloadResults(
  results: ProcessingResponse['results'],
  format: 'jsonl' | 'json' = 'jsonl',
  piiActionOverrides: Record<string, DefaultAction> = {},
  toxicActionOverrides: Record<string, DefaultAction> = {}
) {
  const processedResults = results
    .filter((r) => r.deduplication?.is_duplicate !== true)
    .map((r) => {
      const piiOverride = piiActionOverrides[r.id];
      const toxicOverride = toxicActionOverrides[r.id];

      // Only exclude records the user explicitly marked for removal
      if (piiOverride === 'remove' || toxicOverride === 'remove') {
        return null;
      }

      // Resolve effective actions — treat backend-assigned 'remove' as 'pass' for export
      // (backend removes records that exceed policy thresholds, but we still export them
      // with whatever cleaned text is available so the dataset is never silently empty)
      const backendPiiAction = (r.pii_action as DefaultAction) || 'pass';
      const backendToxicAction = (r.toxic_action as DefaultAction) || 'pass';
      const piiAction = piiOverride || (backendPiiAction === 'remove' ? 'pass' : backendPiiAction);
      const toxicAction = toxicOverride || (backendToxicAction === 'remove' ? 'pass' : backendToxicAction);

      // Build output text by independently applying each detector's action
      let processedText = r.original_text;
      const piiApplied = piiAction !== 'pass' && r.pii_cleaned_text;
      const toxicApplied = toxicAction !== 'pass' && r.toxic_cleaned_text;

      if (piiApplied && toxicApplied) {
        processedText = r.cleaned_text || r.original_text;
      } else if (piiApplied) {
        processedText = r.pii_cleaned_text!;
      } else if (toxicApplied) {
        processedText = r.toxic_cleaned_text!;
      }

      // Build clean export object with original_text and processed_text side by side
      const {
        id, original_text,
        action: _action, cleaned_text: _cleaned,
        pii_cleaned_text: _piiCleaned, toxic_cleaned_text: _toxicCleaned,
        pii_action: _piiAct, toxic_action: _toxicAct,
        ...rest
      } = r;
      return {
        id,
        original_text,
        processed_text: processedText,
        pii_action: piiAction,
        toxic_action: toxicAction,
        ...rest,
      };
    })
    .filter((r) => r !== null);

  let content: string;
  let mimeType: string;

  if (format === 'jsonl') {
    content = processedResults.map((r) => JSON.stringify(r)).join('\n');
    mimeType = 'application/x-ndjson';
  } else {
    content = JSON.stringify(processedResults, null, 2);
    mimeType = 'application/json';
  }

  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `processed_results.${format}`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
