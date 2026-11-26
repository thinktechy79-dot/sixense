import React, { useState, useRef, useEffect } from 'react';
import { Upload, Mic, Square, FileAudio } from 'lucide-react';

export default function AudioInput({ onAudioReady, acceptsMultichannel = false }) {
  const [isRecording, setIsRecording] = useState(false);
  const [fileName, setFileName] = useState('');
  const [audioUrl, setAudioUrl] = useState(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);

  const emitAudio = (file, objectUrl) => {
    setFileName(file.name);
    setAudioUrl((prevUrl) => {
      if (prevUrl) URL.revokeObjectURL(prevUrl);
      return objectUrl;
    });

    if (typeof onAudioReady === 'function') {
      onAudioReady(file);
    } else {
      console.error('AudioInput: onAudioReady prop is missing or not a function.');
    }
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    emitAudio(file, url);
  };

  const startRecording = async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert('Microphone recording is not supported in this browser/context.');
        return;
      }

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : '';

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      chunksRef.current = [];

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const blobType = recorder.mimeType || 'audio/webm';
        const blob = new Blob(chunksRef.current, { type: blobType });
        const recordedFile = new File([blob], 'mic_recording.webm', { type: blobType });
        const url = URL.createObjectURL(blob);

        emitAudio(recordedFile, url);

        if (streamRef.current) {
          streamRef.current.getTracks().forEach((track) => track.stop());
          streamRef.current = null;
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch (err) {
      alert('Microphone access denied or unavailable: ' + err.message);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, [audioUrl]);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-200">Audio Input</h3>
          <p className="text-xs text-slate-400">
            {acceptsMultichannel
              ? 'Upload a multichannel WAV recording (microphone array) for spatial estimation.'
              : 'Upload an audio file (.wav, .mp3, .flac, .ogg) or record directly from your microphone.'}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label className="cursor-pointer inline-flex items-center gap-2 rounded-lg bg-slate-800 hover:bg-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 transition">
            <Upload className="w-4 h-4 text-indigo-400" />
            <span>Upload File</span>
            <input
              type="file"
              accept="audio/*"
              onChange={handleFileUpload}
              className="hidden"
            />
          </label>

          {!isRecording ? (
            <button
              type="button"
              onClick={startRecording}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 px-3.5 py-2 text-xs font-medium text-white transition"
            >
              <Mic className="w-4 h-4" />
              <span>Record Mic</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={stopRecording}
              className="inline-flex items-center gap-2 rounded-lg bg-rose-600 hover:bg-rose-500 px-3.5 py-2 text-xs font-medium text-white animate-pulse transition"
            >
              <Square className="w-4 h-4" />
              <span>Stop</span>
            </button>
          )}
        </div>
      </div>

      {fileName && (
        <div className="rounded-lg bg-slate-950/80 border border-slate-800 p-3 space-y-2">
          <div className="flex items-center gap-2 text-xs text-slate-300">
            <FileAudio className="w-4 h-4 text-emerald-400" />
            <span className="font-mono truncate">{fileName}</span>
          </div>
          {audioUrl && <audio controls src={audioUrl} className="w-full h-9" />}
        </div>
      )}
    </div>
  );
}