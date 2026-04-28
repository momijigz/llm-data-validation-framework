/**
 * Compliance violation mappings for GDPR, HIPAA, and CCPA.
 * Maps detected PII types to specific regulatory sections that may be violated.
 */

import { PIIType, PII_TYPES } from '../types';

export type Severity = 'high' | 'medium' | 'low';
export type Regulation = 'GDPR' | 'HIPAA' | 'CCPA';

export interface ComplianceViolation {
  regulation: Regulation;
  section: string;
  title: string;
  description: string;
  severity: Severity;
  triggeredBy: PIIType[];
}

export interface ComplianceResult {
  regulation: Regulation;
  violations: ComplianceViolation[];
  compliant: boolean;
  totalViolations: number;
  highSeverityCount: number;
}

// High-risk PII types that typically trigger more severe violations
export const HIGH_RISK_PII_TYPES: PIIType[] = [
  'SSN',
  'CREDIT_CARD',
  'PASSPORT',
  'DATE_OF_BIRTH',
  'IBAN',
];

// GDPR Article Violations (EU General Data Protection Regulation)
export const GDPR_VIOLATIONS: ComplianceViolation[] = [
  {
    regulation: 'GDPR',
    section: 'Article 4',
    title: 'Definition of Personal Data',
    description: 'Processing data that relates to an identified or identifiable natural person',
    severity: 'medium',
    triggeredBy: ['PERSON', 'EMAIL', 'PHONE', 'ADDRESS', 'LOCATION'],
  },
  {
    regulation: 'GDPR',
    section: 'Article 5',
    title: 'Principles of Processing',
    description: 'Personal data must be processed lawfully, fairly, and transparently with purpose limitation',
    severity: 'high',
    triggeredBy: [...PII_TYPES], // All PII triggers this
  },
  {
    regulation: 'GDPR',
    section: 'Article 6',
    title: 'Lawfulness of Processing',
    description: 'Processing requires valid legal basis such as consent, contract, or legitimate interest',
    severity: 'high',
    triggeredBy: ['SSN', 'CREDIT_CARD', 'PASSPORT', 'IBAN', 'DATE_OF_BIRTH'],
  },
  {
    regulation: 'GDPR',
    section: 'Article 9',
    title: 'Special Categories of Data',
    description: 'Processing of sensitive personal data (health, biometric, genetic) requires explicit consent',
    severity: 'high',
    triggeredBy: ['DATE_OF_BIRTH', 'SSN'],
  },
  {
    regulation: 'GDPR',
    section: 'Article 17',
    title: 'Right to Erasure',
    description: 'Data subjects have the right to request deletion of their personal data',
    severity: 'medium',
    triggeredBy: ['PERSON', 'EMAIL', 'ADDRESS', 'PHONE'],
  },
  {
    regulation: 'GDPR',
    section: 'Article 32',
    title: 'Security of Processing',
    description: 'Appropriate technical and organizational measures must protect personal data',
    severity: 'high',
    triggeredBy: ['SSN', 'CREDIT_CARD', 'PASSPORT', 'IBAN', 'IP_V4', 'IP_V6'],
  },
];

// HIPAA Violations (Health Insurance Portability and Accountability Act)
export const HIPAA_VIOLATIONS: ComplianceViolation[] = [
  {
    regulation: 'HIPAA',
    section: '164.502',
    title: 'Uses and Disclosures of PHI',
    description: 'Protected Health Information may not be used or disclosed without proper authorization',
    severity: 'high',
    triggeredBy: ['SSN', 'DATE_OF_BIRTH', 'PERSON', 'ADDRESS', 'PHONE', 'EMAIL'],
  },
  {
    regulation: 'HIPAA',
    section: '164.514',
    title: 'De-identification Standard',
    description: 'PHI must be de-identified by removing 18 categories of identifiers per Safe Harbor method',
    severity: 'high',
    triggeredBy: ['SSN', 'DATE_OF_BIRTH', 'EMAIL', 'PHONE', 'IP_V4', 'IP_V6', 'VIN'],
  },
  {
    regulation: 'HIPAA',
    section: '164.524',
    title: 'Access to PHI',
    description: 'Individuals have the right to access and obtain copies of their protected health information',
    severity: 'medium',
    triggeredBy: ['PERSON', 'DATE_OF_BIRTH', 'ADDRESS'],
  },
];

// CCPA Violations (California Consumer Privacy Act)
export const CCPA_VIOLATIONS: ComplianceViolation[] = [
  {
    regulation: 'CCPA',
    section: '1798.100',
    title: 'Right to Know',
    description: 'Consumers have the right to know what personal information is collected about them',
    severity: 'medium',
    triggeredBy: ['PERSON', 'EMAIL', 'PHONE', 'ADDRESS', 'IP_V4'],
  },
  {
    regulation: 'CCPA',
    section: '1798.105',
    title: 'Right to Delete',
    description: 'Consumers can request deletion of personal information collected from them',
    severity: 'medium',
    triggeredBy: ['PERSON', 'EMAIL', 'ADDRESS', 'PHONE', 'CREDIT_CARD'],
  },
  {
    regulation: 'CCPA',
    section: '1798.110',
    title: 'Right to Know Categories',
    description: 'Businesses must disclose categories of personal information collected and purposes',
    severity: 'low',
    triggeredBy: ['SSN', 'CREDIT_CARD', 'DATE_OF_BIRTH', 'VIN'],
  },
];

/**
 * Calculate compliance violations based on detected PII types.
 * Returns results for all three regulations.
 */
export function calculateComplianceViolations(
  piiByType: Record<string, number>
): ComplianceResult[] {
  const detectedTypes = Object.keys(piiByType) as PIIType[];

  const checkViolations = (violations: ComplianceViolation[]): ComplianceViolation[] => {
    return violations.filter((v) =>
      v.triggeredBy.some((type) => detectedTypes.includes(type))
    );
  };

  const buildResult = (
    regulation: Regulation,
    violations: ComplianceViolation[]
  ): ComplianceResult => {
    const triggered = checkViolations(violations);
    return {
      regulation,
      violations: triggered,
      compliant: triggered.length === 0,
      totalViolations: triggered.length,
      highSeverityCount: triggered.filter((v) => v.severity === 'high').length,
    };
  };

  return [
    buildResult('GDPR', GDPR_VIOLATIONS),
    buildResult('HIPAA', HIPAA_VIOLATIONS),
    buildResult('CCPA', CCPA_VIOLATIONS),
  ];
}

/**
 * Get the count of high-risk PII detected.
 */
export function countHighRiskPII(piiByType: Record<string, number>): number {
  return HIGH_RISK_PII_TYPES.reduce((sum, type) => {
    return sum + (piiByType[type] || 0);
  }, 0);
}

/**
 * Get severity color class for styling.
 */
export function getSeverityColor(severity: Severity): string {
  switch (severity) {
    case 'high':
      return 'severity-high';
    case 'medium':
      return 'severity-medium';
    case 'low':
      return 'severity-low';
    default:
      return '';
  }
}
