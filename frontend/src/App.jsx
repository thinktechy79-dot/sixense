import React, { useState } from 'react';
import { AudioWaveform, Play, Loader2, User } from 'lucide-react';
import { SIXENSE_TOOLS } from './toolsConfig';
import AudioInput from './components/AudioInput';
import ResultCard from './components/ResultCard';

export default function App() {
  const [selectedTool, setSelectedTool] = useState(SIXENSE_TOOLS[0]);
  const [audioFile, setAudioFile] = useState(null);
  const [referenceText, setReferenceText] = useState(
    'The quick brown fox jumps over the lazy dog.'
  );
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleSelectTool = (tool) => {
    setSelectedTool(tool);
    setResult(null);
    setError(null);
  };

  const handleAudioReady = (file) => {
    setAudioFile(file);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!audioFile) {
      setError('Please upload or record an audio clip first.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', audioFile);
      if (selectedTool.needsReferenceText && referenceText.trim()) {
        formData.append('reference_text', referenceText.trim());
      }

      const response = await fetch(`/api/predict/${selectedTool.id}`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server responded with ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-indigo-600/20 border border-indigo-500/30">
              <AudioWaveform className="w-6 h-6 text-indigo-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">SIXENSE</h1>
              <p className="text-xs text-slate-400">
                AI-Powered Smart Audio Intelligence Suite
              </p>
            </div>
          </div>
          <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
            Team SIXENSE • SIC Capstone
          </span>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Sidebar Tool Selector */}
        <aside className="lg:col-span-4 space-y-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400 px-1 mb-2">
            Select Audio Intelligence Tool (7)
          </h2>
          {SIXENSE_TOOLS.map((tool) => {
            const active = tool.id === selectedTool.id;
            return (
              <button
                key={tool.id}
                type="button"
                onClick={() => handleSelectTool(tool)}
                className={`w-full text-left rounded-xl p-3.5 border transition ${
                  active
                    ? 'bg-indigo-600/15 border-indigo-500 text-white'
                    : 'bg-slate-900/50 border-slate-800/80 text-slate-300 hover:bg-slate-900 hover:border-slate-700'
                }`}
              >
                <div className="font-semibold text-sm">{tool.name}</div>
                <div className="flex items-center gap-1.5 text-xs text-slate-400 mt-1">
                  <User className="w-3 h-3" />
                  <span>{tool.owner}</span>
                </div>
              </button>
            );
          })}
        </aside>

        {/* Active Workspace */}
        <section className="lg:col-span-8 space-y-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-xl font-bold text-white">{selectedTool.name}</h2>
              <span className="text-xs font-mono px-2.5 py-1 rounded bg-slate-800 text-indigo-300">
                /api/predict/{selectedTool.id}
              </span>
            </div>
            <p className="text-sm text-slate-300 mt-2">{selectedTool.description}</p>
            <p className="text-xs text-slate-400 mt-2">
              Module Owner:{' '}
              <span className="text-slate-200 font-medium">{selectedTool.owner}</span>
            </p>
          </div>

          {selectedTool.needsReferenceText && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400">
                Target Reference Sentence (for Pronunciation Coach)
              </label>
              <input
                type="text"
                value={referenceText}
                onChange={(e) => setReferenceText(e.target.value)}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                placeholder="Enter the phrase you are practicing..."
              />
            </div>
          )}

          <AudioInput
            onAudioReady={handleAudioReady}
            acceptsMultichannel={selectedTool.acceptsMultichannel}
          />

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleAnalyze}
              disabled={loading || !audioFile}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed px-5 py-2.5 text-sm font-semibold text-white transition"
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Running Inference...</span>
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  <span>Run {selectedTool.name}</span>
                </>
              )}
            </button>
          </div>

          {error && (
            <div className="rounded-xl border border-rose-800 bg-rose-950/50 p-4 text-sm text-rose-300">
              {error}
            </div>
          )}

          <ResultCard result={result} />
        </section>
      </main>
    </div>
  );
}