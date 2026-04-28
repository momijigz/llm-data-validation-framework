import { ProcessingProgress } from '../types/index';

export type ProgressStep = 'select' | 'ready' | 'processing' | 'review' | 'complete';

interface StageConfig {
  deduplicationEnabled: boolean;
  piiToxicityEnabled: boolean;
}

interface ProgressBarProps {
  currentStep: ProgressStep;
  progress?: ProcessingProgress | null;
  stageConfig?: StageConfig;
  stage1Complete?: boolean;
}

type StepStatus = 'completed' | 'active' | 'pending' | 'skipped' | 'disabled';

export default function ProgressBar({ currentStep, progress, stageConfig, stage1Complete = false }: ProgressBarProps) {
  const dedupEnabled = stageConfig?.deduplicationEnabled ?? false;

  // Determine step statuses
  const getSelectStatus = (): StepStatus => {
    if (currentStep === 'select') return 'active';
    return 'completed';
  };

  const getReadyStatus = (): StepStatus => {
    if (currentStep === 'select') return 'pending';
    if (currentStep === 'ready') return 'active';
    return 'completed';
  };

  const getStage1Status = (): StepStatus => {
    if (!dedupEnabled) return 'skipped';
    if (stage1Complete) return 'completed';
    if (['select', 'ready'].includes(currentStep)) return 'pending';
    if (currentStep === 'processing' && progress?.stage === 'deduplication') return 'active';
    if (currentStep === 'processing' && progress?.stage !== 'deduplication') return 'completed';
    return 'completed'; // review or complete
  };

  const getStage2Status = (): StepStatus => {
    // Stage 2 is never skipped - something must be selected
    // But it's disabled until Stage 1 completes (if Stage 1 is enabled)
    if (dedupEnabled && !stage1Complete) {
      if (['select', 'ready'].includes(currentStep)) return 'disabled';
      if (currentStep === 'processing' && progress?.stage === 'deduplication') return 'disabled';
    }
    if (stage1Complete && currentStep === 'review') return 'pending'; // Stage 1 done, waiting for Stage 2
    if (['select', 'ready'].includes(currentStep)) return 'pending';
    if (currentStep === 'processing' && progress?.stage !== 'deduplication') return 'active';
    if (currentStep === 'review' || currentStep === 'complete') return 'completed';
    return 'pending';
  };

  const getReviewStatus = (): StepStatus => {
    if (['select', 'ready', 'processing'].includes(currentStep)) return 'pending';
    if (currentStep === 'review') return 'active';
    return 'completed';
  };

  const getCompleteStatus = (): StepStatus => {
    if (currentStep === 'complete') return 'completed';
    return 'pending';
  };

  const renderStep = (
    status: StepStatus,
    label: string,
    stepNumber: number,
    showConnector: boolean = true
  ) => (
    <div className={`progress-step ${status}`}>
      <div className="step-indicator">
        {status === 'completed' ? (
          <span className="step-check">&#10003;</span>
        ) : status === 'skipped' ? (
          <span className="step-skip">—</span>
        ) : status === 'disabled' ? (
          <span className="step-lock">&#128274;</span>
        ) : (
          <span className="step-number">{stepNumber}</span>
        )}
      </div>
      <span className="step-label">
        {label}
        {status === 'skipped' && <span className="step-skipped-text">(Skipped)</span>}
        {status === 'disabled' && <span className="step-skipped-text">(Locked)</span>}
      </span>
      {showConnector && <div className="step-connector" />}
    </div>
  );

  // Calculate step numbers (skip numbers for skipped steps)
  let stepNum = 1;
  const selectNum = stepNum++;
  const readyNum = stepNum++;
  const stage1Num = dedupEnabled ? stepNum++ : stepNum;
  const stage2Num = stepNum++; // Stage 2 is never skipped
  const reviewNum = stepNum++;
  const completeNum = stepNum;

  return (
    <div className="progress-bar-container">
      <div className="progress-steps">
        {renderStep(getSelectStatus(), 'Select File', selectNum)}
        {renderStep(getReadyStatus(), 'File Ready', readyNum)}
        {renderStep(getStage1Status(), 'Stage 1: Deduplication', stage1Num)}
        {renderStep(getStage2Status(), 'Stage 2: PII + Toxicity', stage2Num)}
        {renderStep(getReviewStatus(), 'Review', reviewNum)}
        {renderStep(getCompleteStatus(), 'Complete', completeNum, false)}
      </div>

      {currentStep === 'processing' && progress && (
        <div className="progress-detail">
          <div className="progress-bar-track">
            <div
              className="progress-bar-fill"
              style={{ width: `${(progress.processed / progress.total) * 100}%` }}
            />
          </div>
          <span className="progress-text">
            {progress.stage === 'deduplication' ? 'Deduplication: ' : 'Processing: '}
            record {progress.processed} / {progress.total}
          </span>
        </div>
      )}
    </div>
  );
}
