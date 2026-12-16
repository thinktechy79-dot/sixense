import React, { useState } from 'react';
import {
  Activity,
  Baby,
  BrainCircuit,
  ChevronRight,
  Disc3,
  Heart,
  Loader2,
  MapPin,
  Mic2,
  Play,
  ShieldCheck,
  Sparkles,
  Siren,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { SIXENSE_TOOLS } from './toolsConfig';
import AudioInput from './components/AudioInput';
import ResultCard from './components/ResultCard';
import { playUiSound } from './soundEffects';

export default function App() {
  const [selectedTool, setSelectedTool] = useState(SIXENSE_TOOLS[0]);
  const [audioFile, setAudioFile] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [referenceText, setReferenceText] = useState(
    'The quick brown fox jumps over the lazy dog.'
  );
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [soundEnabled, setSoundEnabled] = useState(false);
  const [instrumentMode, setInstrumentMode] = useState('mix');

  const playSound = (type) => {
    if (soundEnabled) playUiSound(type);
  };

  const toolIcons = {
    street_sounds: Siren,
    deepfake: ShieldCheck,
    baby_audio: Baby,
    emotion: Activity,
    localization: MapPin,
    music_transcription: Disc3,
    pronunciation: Mic2,
  };
  const ActiveIcon = toolIcons[selectedTool.id] || BrainCircuit;

  const handleSelectTool = (tool) => {
    playSound('select');
    setSelectedTool(tool);
    setResult(null);
    setError(null);
  };

  const handleAudioReady = (file) => {
    setAudioFile(file);
    setResult(null);
    setError(null);
  };

  const handleAudioClear = () => {
    setAudioFile(null);
    setResult(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!audioFile) {
      setError('Please upload or record an audio clip first.');
      return;
    }
    if (selectedTool.needsReferenceText && !referenceText.trim()) {
      setError('Enter a reference sentence before running the pronunciation coach.');
      return;
    }

    setLoading(true);
    playSound('start');
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', audioFile);
      if (selectedTool.id === 'music_transcription') {
        formData.append('instrument_mode', instrumentMode);
      }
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
      playSound('success');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed. Please try again.');
      playSound('error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />

      <header className="topbar">
        <a className="brand" href="/" aria-label="SIXENSE home">
          <span className="brand-mark"><Sparkles className="w-5 h-5" /></span>
          <span className="brand-name">SIXENSE</span>
        </a>
        <div className="topbar-status">
          <span className="status-dot" />
          <span>AI systems online</span>
          <span className="status-divider" />
          <span className="status-team">SIC Capstone</span>
        </div>
        <button
          type="button"
          className={`sound-toggle ${soundEnabled ? 'is-on' : ''}`}
          onClick={() => {
            const enabled = !soundEnabled;
            setSoundEnabled(enabled);
            if (enabled) playUiSound('toggle');
          }}
          aria-pressed={soundEnabled}
          aria-label={`Turn interface sounds ${soundEnabled ? 'off' : 'on'}`}
          title={`Interface sounds ${soundEnabled ? 'on' : 'off'}`}
        >
          {soundEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
          <span>Sound {soundEnabled ? 'on' : 'off'}</span>
        </button>
      </header>

      <main className="dashboard">
        <aside className="tool-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Intelligence suite</span>
              <h2>Audio models</h2>
            </div>
            <span className="count-badge">07</span>
          </div>

          <nav className="tool-list" aria-label="Audio intelligence tools">
            {SIXENSE_TOOLS.map((tool) => {
              const active = tool.id === selectedTool.id;
              const ToolIcon = toolIcons[tool.id] || BrainCircuit;
              return (
                <button
                  key={tool.id}
                  type="button"
                  onClick={() => handleSelectTool(tool)}
                  className={`tool-item ${active ? 'active' : ''}`}
                  aria-current={active ? 'page' : undefined}
                  disabled={loading}
                >
                  <span className="tool-icon"><ToolIcon className="w-5 h-5" /></span>
                  <span className="tool-copy">
                    <strong>{tool.name}</strong>
                  </span>
                  <ChevronRight className="tool-arrow w-4 h-4" />
                </button>
              );
            })}
          </nav>
        </aside>

        <section className="workspace">
          <div className="workspace-header">
            <div className="active-model">
              <span className="active-icon"><ActiveIcon className="w-6 h-6" /></span>
              <div>
                <span className="eyebrow">Active model</span>
                <h1>{selectedTool.name}</h1>
              </div>
            </div>
          </div>

          <p className="model-description">{selectedTool.description}</p>

          <ol className="workflow" aria-label="Analysis steps">
            <li className="workflow-step complete">
              <span className="workflow-number">01</span>
              <span>Choose a model</span>
            </li>
            <li className={`workflow-step ${audioFile ? 'complete' : 'current'}`}>
              <span className="workflow-number">02</span>
              <span>Add audio</span>
            </li>
            <li className={`workflow-step ${result ? 'complete' : audioFile ? 'current' : ''}`}>
              <span className="workflow-number">03</span>
              <span>Get insights</span>
            </li>
          </ol>

          <div className="workspace-grid">
            <div className="control-stack">
              {selectedTool.needsReferenceText && (
                <div className="reference-card">
                  <label htmlFor="reference-text">Target reference sentence</label>
                  <input
                    id="reference-text"
                    type="text"
                    value={referenceText}
                    onChange={(e) => setReferenceText(e.target.value)}
                    placeholder="Enter the phrase you are practicing..."
                    disabled={loading}
                  />
                  <small className="field-hint">The model will compare your recording with this phrase.</small>
                </div>
              )}

              {selectedTool.id === 'music_transcription' && (
                <div className="instrument-mode-card">
                  <label htmlFor="instrument-mode">Instrument separation</label>
                  <select
                    id="instrument-mode"
                    value={instrumentMode}
                    onChange={(e) => setInstrumentMode(e.target.value)}
                    disabled={loading}
                  >
                    <option value="all">All separated parts (requires Demucs)</option>
                    <option value="piano">Piano part</option>
                    <option value="guitar">Guitar part</option>
                    <option value="bass">Bass part</option>
                    <option value="vocals">Vocal part</option>
                    <option value="mix">Full mix (no separation)</option>
                  </select>
                  <small className="field-hint">
                    Separate piano, guitar, bass, vocals and other before note detection. Separation modes need the optional Demucs install; its model downloads on first use.
                  </small>
                </div>
              )}

              <AudioInput
                onAudioReady={handleAudioReady}
                onAudioClear={handleAudioClear}
                onError={setError}
                onRecordingChange={setIsRecording}
                acceptsMultichannel={selectedTool.acceptsMultichannel}
                onSound={playSound}
                disabled={loading}
              />

              {error && <div className="error-card" role="alert">{error}</div>}

              <button
                type="button"
                onClick={handleAnalyze}
                disabled={loading || isRecording || !audioFile}
                className="analyze-button"
                aria-live="polite"
                aria-describedby="analysis-hint"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" />
                    <span>Running analysis</span>
                  </>
                ) : (
                  <>
                    <Play className="w-5 h-5 fill-current" />
                    <span>Run analysis</span>
                    <span className="button-key">↵</span>
                  </>
                )}
              </button>
              <p className="action-hint" id="analysis-hint">
                {isRecording
                  ? 'Stop your recording to continue.'
                  : !audioFile
                    ? 'Add an audio clip above to enable analysis.'
                    : selectedTool.needsReferenceText && !referenceText.trim()
                      ? 'Enter a target sentence before running this model.'
                      : 'Your audio stays in this session and is sent only when you run analysis.'}
              </p>
            </div>

            <aside className="result-column">
              <ResultCard result={result} />
              {!result && (
                <div className="empty-result">
                  <div className="empty-visual">
                    <svg className="sonar-art" viewBox="0 0 180 140" role="presentation">
                      <defs>
                        <linearGradient id="sonar-gradient" x1="0" y1="1" x2="1" y2="0">
                          <stop offset="0" stopColor="#9ebbaa" stopOpacity="0" />
                          <stop offset="1" stopColor="#9ebbaa" stopOpacity=".5" />
                        </linearGradient>
                      </defs>
                      <circle className="sonar-ring ring-one" cx="90" cy="70" r="52" />
                      <circle className="sonar-ring ring-two" cx="90" cy="70" r="37" />
                      <circle className="sonar-ring ring-three" cx="90" cy="70" r="22" />
                      <path className="sonar-sweep" d="M90 70 L129 38 A52 52 0 0 1 140 70 Z" />
                      <circle className="sonar-ping ping-one" cx="123" cy="52" r="3" />
                      <circle className="sonar-ping ping-two" cx="64" cy="93" r="2.5" />
                      <path className="sonar-wave" d="M69 70h7l4-12 8 24 7-19 6 14 4-7h7" />
                    </svg>
                  </div>
                  <span className="eyebrow">Waiting for input</span>
                  <h3>Your insight will appear here</h3>
                  <p>Upload or record audio, then run the selected model.</p>
                </div>
              )}
            </aside>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div className="site-footer-content">
          <div className="site-footer-copy">
            <p>
              Crafted <span className="footer-with-heart">with<Heart className="footer-heart" aria-hidden="true" /></span> by the SIXENSE team for the Samsung Innovation Campus
            </p>
            <p className="site-footer-names">
              Anthony Tabet · Anthony-Charbel Rouhana Younes · Christy Khalifé · Michael Osta · Mohammad Assaf
            </p>
          </div>
          <div className="footer-brand" aria-label="SIXENSE">
          <svg className="footer-logo" viewBox="0 0 24 24" aria-hidden="true">
            <rect x="3" y="10" width="2" height="4" />
            <rect x="7" y="6" width="2" height="12" />
            <rect x="11" y="3" width="2" height="18" />
            <rect x="15" y="8" width="2" height="8" />
            <rect x="19" y="6" width="2" height="12" />
          </svg>
            <span>SIXENSE</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
