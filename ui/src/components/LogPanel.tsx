import { useEffect, useRef } from 'react';
import { LogEntry, LogLevel } from '../types';

interface LogPanelProps {
  logs: LogEntry[];
  isProcessing: boolean;
}

const levelStyles: Record<LogLevel, { color: string; icon: string }> = {
  info: { color: '#89b4fa', icon: 'ℹ' },
  success: { color: '#a6e3a1', icon: '✓' },
  warn: { color: '#f9e2af', icon: '⚠' },
  error: { color: '#f38ba8', icon: '✗' },
};

export default function LogPanel({ logs, isProcessing }: LogPanelProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs.length]);

  return (
    <div className="card" style={{ padding: '0.75rem 1rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
        <h2 className="card-header" style={{ margin: 0, fontSize: '0.85rem' }}>Processing Logs</h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          {isProcessing && (
            <span style={{ display: 'flex', alignItems: 'center', gap: '4px', fontSize: '0.7rem', color: '#2563eb' }}>
              <span className="spinner" style={{ width: 10, height: 10 }} />
              Live
            </span>
          )}
        </div>
      </div>

      <div
        style={{
          maxHeight: '200px',
          overflowY: 'auto',
          fontFamily: 'ui-monospace, "Cascadia Code", "Source Code Pro", Menlo, Consolas, monospace',
          fontSize: '0.72rem',
          lineHeight: '1.6',
          background: '#1e1e2e',
          color: '#cdd6f4',
          borderRadius: '6px',
          padding: '0.5rem 0.75rem',
        }}
      >
        {logs.length === 0 && !isProcessing && (
          <div style={{ color: '#6c7086', textAlign: 'center', padding: '1rem 0' }}>
            Logs will appear here when processing starts
          </div>
        )}

        {logs.map((log, idx) => {
          const style = levelStyles[log.level] || levelStyles.info;
          return (
            <div
              key={idx}
              style={{
                padding: '2px 0',
                borderBottom: idx < logs.length - 1 ? '1px solid #313244' : 'none',
                display: 'flex',
                alignItems: 'flex-start',
                gap: '6px',
              }}
            >
              <span style={{ color: style.color, flexShrink: 0, width: '14px', textAlign: 'center' }}>
                {style.icon}
              </span>
              <span style={{ color: style.color }}>{log.message}</span>
            </div>
          );
        })}

        {isProcessing && logs.length > 0 && (
          <div style={{ color: '#a6adc8', padding: '2px 0', display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span className="spinner" style={{ width: 10, height: 10, display: 'inline-block' }} />
            Processing...
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}
