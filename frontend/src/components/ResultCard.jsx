import React from 'react';
import { CheckCircle2, AlertTriangle, Download, FlaskConical } from 'lucide-react';
import { downloadMidi } from '../utils/midiExport';

export default function ResultCard({ result }) {
  if (!result) return null;

  const scoreEntries = Object.entries(result.scores || {});
  const noteMetric = result.tool === 'music_transcription' ? scoreEntries[0] : null;

  return (
    <div className="result-card">
      <div className="result-header">
        <div>
          <span className="eyebrow">Prediction result</span>
          <h3>
            {result.status === 'demo' || result.status === 'prototype'
              ? <FlaskConical className="w-5 h-5" />
              : <CheckCircle2 className="w-5 h-5" />}
            <span>{result.primary_label}</span>
          </h3>
        </div>
        <div className="confidence">
          <span>{noteMetric?.[0] || 'Confidence'}</span>
          <strong>
            {((noteMetric?.[1] ?? result.confidence) * 100).toFixed(1)}%
          </strong>
        </div>
      </div>

      {result.tool === 'music_transcription' && result.details?.notes?.length > 0 && (
        <button className="midi-download" onClick={() => downloadMidi(result.details.notes)}>
          <Download className="w-4 h-4" /> Download MIDI
        </button>
      )}

      {result.warnings?.length > 0 && (
        <div className="warning-card">
          {result.warnings.map((w, idx) => (
            <div key={idx}>
              <AlertTriangle className="w-4 h-4" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {scoreEntries.length > 0 && (
        <div className="score-list">
          <h4>Class / metric breakdown</h4>
          {scoreEntries.map(([label, val]) => (
            <div key={label} className="score-row">
              <div className="score-label">
                <span>{label}</span>
                <strong>{(val * 100).toFixed(1)}%</strong>
              </div>
              <div className="score-track">
                <div
                  className="score-fill"
                  style={{ width: `${Math.min(100, Math.max(0, val * 100))}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {result.details && Object.keys(result.details).length > 0 && (
        <div className="details-block">
          <h4>Tool details & metadata</h4>
          <pre>{JSON.stringify(result.details, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}
