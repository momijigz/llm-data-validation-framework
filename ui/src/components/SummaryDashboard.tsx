import { useMemo } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Legend,
} from 'recharts';
import { ProcessingResponse, DefaultAction } from '../types';
import {
  calculateComplianceViolations,
  countHighRiskPII,
  ComplianceResult,
  ComplianceViolation,
} from '../config/compliance';

interface SummaryDashboardProps {
  response: ProcessingResponse;
  preset: string | null;
  piiActionOverrides?: Record<string, DefaultAction>;
  toxicActionOverrides?: Record<string, DefaultAction>;
}

// Determine which detection modes are active from config_used
const getActiveModes = (configUsed: Record<string, unknown>) => {
  const piiEnabled = configUsed.pii_enabled !== false; // default to true for backwards compatibility
  const toxicityConfig = configUsed.toxicity as { enabled?: boolean } | undefined;
  const toxicityEnabled = toxicityConfig?.enabled === true;
  const dedupConfig = configUsed.deduplication as { enabled?: boolean; dedup_type?: string } | undefined;
  const dedupEnabled = dedupConfig?.enabled === true;
  const dedupMethod = dedupConfig?.dedup_type || null;
  return { piiEnabled, toxicityEnabled, dedupEnabled, dedupMethod };
};

// Chart colors matching existing CSS variables
const COLORS = {
  primary: '#2563eb',
  success: '#16a34a',
  warning: '#ca8a04',
  error: '#dc2626',
  secondary: '#64748b',
};

const ACTION_COLORS: Record<string, string> = {
  pass: '#16a34a',
  anonymize: '#2563eb',
  redact: '#3b82f6',
  hash: '#6366f1',
  mask: '#8b5cf6',
  substitute: '#a78bfa',
  remove: '#dc2626',
  flag: '#ca8a04',
};

export default function SummaryDashboard({ response, preset, piiActionOverrides = {}, toxicActionOverrides = {} }: SummaryDashboardProps) {
  const { stats, results, config_used } = response;

  // Determine which detection modes are active
  const { piiEnabled, toxicityEnabled, dedupEnabled, dedupMethod } = getActiveModes(config_used);

  // Stage 2 results (non-duplicates) — same as ResultsDisplay
  const stage2Results = useMemo(() => {
    return results.filter((r) => r.deduplication?.is_duplicate !== true);
  }, [results]);

  // Clean records — matches Stage 2 summary exactly
  const cleanCount = useMemo(() => {
    return stage2Results.filter(r =>
      (r.pii_status === 'clean' || !piiEnabled) &&
      (r.toxic_status === 'clean' || !toxicityEnabled)
    ).length;
  }, [stage2Results, piiEnabled, toxicityEnabled]);

  // PII records count (records with PII, not total PII entities)
  const piiRecordsCount = useMemo(() => {
    return stage2Results.filter(r => r.pii_count && r.pii_count > 0).length;
  }, [stage2Results]);

  // Records that have BOTH PII and toxicity (overlap between categories)
  const overlapCount = useMemo(() => {
    if (!piiEnabled || !toxicityEnabled) return 0;
    return stage2Results.filter(r =>
      (r.pii_count && r.pii_count > 0) && r.toxicity?.is_toxic === true
    ).length;
  }, [stage2Results, piiEnabled, toxicityEnabled]);

  // Calculate PII by type chart data
  const piiTypeData = useMemo(() => {
    const total = Object.values(stats.pii_by_type).reduce((a, b) => a + b, 0);
    return Object.entries(stats.pii_by_type)
      .map(([type, count]) => ({
        type: type.replace(/_/g, ' '),
        count,
        percentage: total > 0 ? ((count / total) * 100).toFixed(1) : '0',
      }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10); // Top 10 types
  }, [stats.pii_by_type]);

  // Calculate separate PII and toxicity action distributions
  const piiActionData = useMemo(() => {
    if (!piiEnabled) return [];
    const counts: Record<string, number> = {};
    stage2Results.forEach((r) => {
      const action = piiActionOverrides[r.id] || (r.pii_action as DefaultAction) || 'pass';
      const label = action;
      counts[label] = (counts[label] || 0) + 1;
    });
    const total = stage2Results.length;
    return Object.entries(counts).map(([action, count]) => ({
      action,
      count,
      percentage: total > 0 ? ((count / total) * 100).toFixed(1) : '0',
      color: ACTION_COLORS[action] || COLORS.primary,
    }));
  }, [stage2Results, piiActionOverrides, piiEnabled]);

  const toxicActionData = useMemo(() => {
    if (!toxicityEnabled) return [];
    const counts: Record<string, number> = {};
    stage2Results.forEach((r) => {
      const action = toxicActionOverrides[r.id] || (r.toxic_action as DefaultAction) || 'pass';
      const label = action;
      counts[label] = (counts[label] || 0) + 1;
    });
    const total = stage2Results.length;
    return Object.entries(counts).map(([action, count]) => ({
      action,
      count,
      percentage: total > 0 ? ((count / total) * 100).toFixed(1) : '0',
      color: ACTION_COLORS[action] || COLORS.error,
    }));
  }, [stage2Results, toxicActionOverrides, toxicityEnabled]);

  // Calculate confidence distribution
  const confidenceData = useMemo(() => {
    const ranges = [
      { range: '0-50%', min: 0, max: 0.5, count: 0 },
      { range: '50-70%', min: 0.5, max: 0.7, count: 0 },
      { range: '70-85%', min: 0.7, max: 0.85, count: 0 },
      { range: '85-100%', min: 0.85, max: 1.01, count: 0 },
    ];

    results.forEach((r) => {
      (r.pii_entities || []).forEach((entity) => {
        const range = ranges.find(
          (rng) => entity.confidence >= rng.min && entity.confidence < rng.max
        );
        if (range) range.count++;
      });
    });

    return ranges.map((r) => ({ range: r.range, count: r.count }));
  }, [results]);

  // Calculate high-risk PII count
  const highRiskCount = useMemo(() => {
    return countHighRiskPII(stats.pii_by_type);
  }, [stats.pii_by_type]);

  // Calculate records requiring review
  const reviewCount = stats.records_flagged;

  // Calculate compliance violations
  const complianceResults = useMemo(() => {
    return calculateComplianceViolations(stats.pii_by_type);
  }, [stats.pii_by_type]);

  // Calculate toxicity by level data
  const toxicityByLevelData = useMemo(() => {
    if (!stats.toxicity_by_level) return [];
    const levelOrder = ['LOW', 'MEDIUM', 'HIGH', 'SEVERE'];
    const levelColors: Record<string, string> = {
      LOW: '#facc15',
      MEDIUM: '#f97316',
      HIGH: '#ef4444',
      SEVERE: '#991b1b',
    };
    return levelOrder
      .filter((level) => stats.toxicity_by_level![level] > 0)
      .map((level) => ({
        level,
        count: stats.toxicity_by_level![level],
        color: levelColors[level],
      }));
  }, [stats.toxicity_by_level]);

  // Calculate toxic content categories from results
  const toxicityCategoryData = useMemo(() => {
    const categories: Record<string, number> = {};
    results.forEach((r) => {
      if (r.toxicity?.spans) {
        r.toxicity.spans.forEach((span) => {
          const category = span.category || span.toxicity_type || 'Unknown';
          categories[category] = (categories[category] || 0) + 1;
        });
      }
    });
    return Object.entries(categories)
      .map(([category, count]) => ({ category, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10);
  }, [results]);

  // Custom label renderer for pie chart
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const renderPieLabel = (entry: any) => {
    return `${entry.action} (${entry.percentage}%)`;
  };

  return (
    <div className="summary-dashboard">
      {/* Scorecards */}
      <div className="card">
        <h2 className="card-header">Key Metrics</h2>
        <div className="scorecard-grid">
          {/* Core metrics — matching Stage 2 summary */}
          <div className="scorecard">
            <div className="scorecard-value">{stage2Results.length}</div>
            <div className="scorecard-label">Total Records</div>
          </div>
          <div className="scorecard scorecard-success">
            <div className="scorecard-value">{cleanCount}</div>
            <div className="scorecard-label">Clean</div>
          </div>
          {/* Toxicity-specific metrics */}
          {toxicityEnabled && (
            <>
              <div className="scorecard scorecard-error">
                <div className="scorecard-value">{stats.records_with_toxicity || 0}</div>
                <div className="scorecard-label">Toxic Records</div>
              </div>
              <div className="scorecard scorecard-warning">
                <div className="scorecard-value">
                  {(stats.toxicity_by_level?.HIGH || 0) + (stats.toxicity_by_level?.SEVERE || 0)}
                </div>
                <div className="scorecard-label">High Severity</div>
              </div>
            </>
          )}
          {/* PII-specific metrics */}
          {piiEnabled && (
            <>
              <div className="scorecard">
                <div className="scorecard-value">{piiRecordsCount}</div>
                <div className="scorecard-label">PII Records</div>
              </div>
              <div className="scorecard scorecard-warning">
                <div className="scorecard-value">{highRiskCount}</div>
                <div className="scorecard-label">High-Risk PII</div>
              </div>
            </>
          )}
          {/* Overlap metric — records flagged by BOTH PII and toxicity */}
          {piiEnabled && toxicityEnabled && (
            <div className="scorecard">
              <div className="scorecard-value">{overlapCount}</div>
              <div className="scorecard-label">PII + Toxic (Overlap)</div>
            </div>
          )}
          {/* Deduplication metrics */}
          {dedupEnabled && (
            <>
              <div className="scorecard">
                <div className="scorecard-value">{stats.records_deduplicated || 0}</div>
                <div className="scorecard-label">Duplicates Removed</div>
              </div>
              <div className="scorecard">
                <div className="scorecard-value" style={{ fontSize: '0.9rem' }}>
                  {dedupMethod === 'fuzzy' ? 'MinHash' : 'Exact'}
                </div>
                <div className="scorecard-label">Dedup Method</div>
              </div>
            </>
          )}
          {/* Review metrics */}
          <div className="scorecard scorecard-error">
            <div className="scorecard-value">{reviewCount}</div>
            <div className="scorecard-label">Requires Review</div>
          </div>
        </div>
      </div>

      {/* Charts Row */}
      <div className="charts-row">
        {/* PII by Type Bar Chart - only show when PII detection is enabled */}
        {piiEnabled && (
          <div className="card chart-card">
            <h3 className="card-header">PII Detected by Type</h3>
            {piiTypeData.length > 0 ? (
              <div className="chart-container">
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={piiTypeData} layout="vertical" margin={{ left: 20 }}>
                    <XAxis type="number" />
                    <YAxis type="category" dataKey="type" width={100} tick={{ fontSize: 12 }} />
                    <Tooltip
                      formatter={(value) => [value, 'Count']}
                      labelFormatter={(label) => `Type: ${label}`}
                    />
                    <Bar dataKey="count" fill={COLORS.primary} radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="empty-chart">No PII detected</div>
            )}
          </div>
        )}

        {/* Toxicity by Level Bar Chart - only show when content moderation is enabled */}
        {toxicityEnabled && (
          <div className="card chart-card">
            <h3 className="card-header">Toxicity by Severity Level</h3>
            {toxicityByLevelData.length > 0 ? (
              <div className="chart-container">
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={toxicityByLevelData} margin={{ left: 20 }}>
                    <XAxis dataKey="level" />
                    <YAxis />
                    <Tooltip formatter={(value) => [value, 'Records']} />
                    <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                      {toxicityByLevelData.map((entry, index) => (
                        <Cell key={index} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="empty-chart">No toxic content detected</div>
            )}
          </div>
        )}

        {/* PII Action Distribution Pie Chart */}
        {piiEnabled && (
          <div className="card chart-card">
            <h3 className="card-header">PII Actions</h3>
            {piiActionData.length > 0 ? (
              <div className="chart-container">
                <ResponsiveContainer width="100%" height={300}>
                  <PieChart>
                    <Pie
                      data={piiActionData}
                      dataKey="count"
                      nameKey="action"
                      cx="50%"
                      cy="50%"
                      outerRadius={90}
                      label={renderPieLabel}
                      labelLine={true}
                    >
                      {piiActionData.map((entry, index) => (
                        <Cell key={index} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip formatter={(value) => [value, 'Records']} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="empty-chart">No records processed</div>
            )}
          </div>
        )}

        {/* Toxicity Action Distribution Pie Chart */}
        {toxicityEnabled && (
          <div className="card chart-card">
            <h3 className="card-header">Toxicity Actions</h3>
            {toxicActionData.length > 0 ? (
              <div className="chart-container">
                <ResponsiveContainer width="100%" height={300}>
                  <PieChart>
                    <Pie
                      data={toxicActionData}
                      dataKey="count"
                      nameKey="action"
                      cx="50%"
                      cy="50%"
                      outerRadius={90}
                      label={renderPieLabel}
                      labelLine={true}
                    >
                      {toxicActionData.map((entry, index) => (
                        <Cell key={index} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip formatter={(value) => [value, 'Records']} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="empty-chart">No records processed</div>
            )}
          </div>
        )}
      </div>

      {/* Confidence Distribution - only show when PII detection is enabled */}
      {piiEnabled && (
        <div className="card">
          <h3 className="card-header">Detection Confidence Distribution</h3>
          {stats.pii_detected > 0 ? (
            <div className="chart-container chart-container-small">
              <ResponsiveContainer width="100%" height={200}>
                <BarChart data={confidenceData}>
                  <XAxis dataKey="range" />
                  <YAxis />
                  <Tooltip formatter={(value) => [value, 'Detections']} />
                  <Bar dataKey="count" fill={COLORS.secondary} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty-chart">No PII detected to analyze confidence</div>
          )}
        </div>
      )}

      {/* Toxicity Categories - only show when content moderation is enabled */}
      {toxicityEnabled && toxicityCategoryData.length > 0 && (
        <div className="card">
          <h3 className="card-header">Toxic Content by Category</h3>
          <div className="chart-container chart-container-small">
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={toxicityCategoryData} layout="vertical" margin={{ left: 20 }}>
                <XAxis type="number" />
                <YAxis type="category" dataKey="category" width={120} tick={{ fontSize: 12 }} />
                <Tooltip formatter={(value) => [value, 'Instances']} />
                <Bar dataKey="count" fill={COLORS.error} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Compliance Violations - only show when PII detection is enabled */}
      {piiEnabled && <ComplianceSection results={complianceResults} preset={preset} />}
    </div>
  );
}

// Compliance Section Sub-component
function ComplianceSection({ results, preset }: { results: ComplianceResult[]; preset: string | null }) {
  // Filter compliance results based on selected preset
  const filteredResults = results.filter((result) => {
    if (preset === 'gdpr') return result.regulation === 'GDPR';
    if (preset === 'hipaa') return result.regulation === 'HIPAA';
    if (preset === 'ccpa') return result.regulation === 'CCPA';
    return true; // Show all for other presets or custom mode
  });

  if (filteredResults.length === 0) {
    return null;
  }

  return (
    <div className="card">
      <h2 className="card-header">Compliance Analysis</h2>
      <p className="compliance-subtitle">
        Based on detected PII types, the following regulatory sections may require attention:
      </p>
      <div className="compliance-grid">
        {filteredResults.map((result) => (
          <ComplianceCard key={result.regulation} result={result} />
        ))}
      </div>
    </div>
  );
}

function ComplianceCard({ result }: { result: ComplianceResult }) {
  return (
    <div className={`compliance-card ${result.compliant ? 'compliant' : 'non-compliant'}`}>
      <div className="compliance-header">
        <span className="compliance-regulation">{result.regulation}</span>
        <span
          className={`compliance-status ${result.compliant ? 'status-compliant' : 'status-violation'}`}
        >
          {result.compliant ? 'No Issues' : `${result.totalViolations} Issue${result.totalViolations > 1 ? 's' : ''}`}
        </span>
      </div>

      {!result.compliant && (
        <div className="violations-list">
          {result.violations.map((v) => (
            <ViolationItem key={v.section} violation={v} />
          ))}
        </div>
      )}

      {result.compliant && (
        <div className="compliant-message">
          No PII types detected that would trigger {result.regulation} compliance concerns.
        </div>
      )}
    </div>
  );
}

function ViolationItem({ violation }: { violation: ComplianceViolation }) {
  return (
    <div className={`violation-item severity-${violation.severity}`}>
      <div className="violation-header">
        <span className="violation-section">{violation.section}</span>
        <span className={`violation-severity severity-${violation.severity}`}>
          {violation.severity}
        </span>
      </div>
      <div className="violation-title">{violation.title}</div>
      <div className="violation-description">{violation.description}</div>
    </div>
  );
}
