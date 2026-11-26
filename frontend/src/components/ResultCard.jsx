import React from 'react';
import { CheckCircle2, AlertTriangle } from 'lucide-react';

export default function ResultCard({ result }) {
  if (!result) return null;

  const scoreEntries = Object.entries(result.scores || {});

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-5">
      <div className="flex items-start justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <span className="text-xs uppercase tracking-wider text-indigo-400 font-semibold">
            Prediction Result
          </span>
          <h3 className="text-xl font-bold text-white mt-1 flex items-center gap-2">
            <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
            <span>{result.primary_label}</span>
          </h3>
        </div>
        <div className="text-right">
          <span className="text-xs text-slate-400 block">Confidence</span>
          <span className="text-lg font-mono font-bold text-emerald-400">
            {(result.confidence * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      {result.warnings?.length > 0 && (
        <div className="rounded-lg bg-amber-950/50 border border-amber-800/60 p-3 space-y-1">
          {result.warnings.map((w, idx) => (
            <div key={idx} className="flex items-center gap-2 text-xs text-amber-300">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {scoreEntries.length > 0 && (
        <div className="space-y-2.5">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Class / Metric Breakdown
          </h4>
          {scoreEntries.map(([label, val]) => (
            <div key={label} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-slate-300">{label}</span>
                <span className="font-mono text-slate-400">{(val * 100).toFixed(1)}%</span>
              </div>
              <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-indigo-500 rounded-full transition-all"
                  style={{ width: `${Math.min(100, Math.max(0, val * 100))}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {result.details && Object.keys(result.details).length > 0 && (
        <div className="space-y-2">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Tool Details & Metadata
          </h4>
          <pre className="rounded-lg bg-slate-950 p-3 text-xs font-mono text-slate-300 overflow-x-auto border border-slate-800">
            {JSON.stringify(result.details, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}
