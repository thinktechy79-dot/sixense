import React, { useState, useRef, useEffect } from 'react';
import { Upload, Mic, Square, FileAudio, X } from 'lucide-react';

const formatFileSize = (size) => {
  if (size < 1024 * 1024) return `${Math.max(1, Math.round(size / 1024))} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
};

export default function AudioInput({
  onAudioReady,
  onAudioClear,
  onError,
  onSound,
  onRecordingChange,
  acceptsMultichannel = false,
  disabled = false,
}) {
  const [isRecording, setIsRecording] = useState(false);
  const [fileName, setFileName] = useState('');
  const [fileSize, setFileSize] = useState(0);
  const [audioUrl, setAudioUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);

  const emitAudio = (file, objectUrl) => {
    setFileName(file.name);
    setFileSize(file.size);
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

  const handleSelectedFile = (file) => {
    if (!file || disabled) return;
    const url = URL.createObjectURL(file);
    emitAudio(file, url);
    onSound?.('upload');
  };

  const handleFileUpload = (e) => {
    handleSelectedFile(e.target.files?.[0]);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    handleSelectedFile(e.dataTransfer.files?.[0]);
  };

  const clearAudio = () => {
    setFileName('');
    setFileSize(0);
    setAudioUrl(null);
    onAudioClear?.();
  };

  const startRecording = async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        onError?.('Microphone recording is not supported in this browser. Try uploading an audio file instead.');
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
      onRecordingChange?.(true);
      onSound?.('record');
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Microphone access was denied or unavailable.';
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
      onError?.(`Microphone access failed: ${message}`);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      onRecordingChange?.(false);
      onSound?.('stop');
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
    <div className="audio-card">
      <div className="audio-heading">
        <div>
          <span className="eyebrow">Audio input</span>
          <h3>Add an audio clip</h3>
        </div>
        <span className="format-chip">{acceptsMultichannel ? 'MULTICHANNEL' : 'AUDIO'}</span>
      </div>

      <label
        className={`upload-zone ${isDragging ? 'dragging' : ''} ${disabled ? 'disabled' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        <input
          type="file"
          accept="audio/*"
          onChange={handleFileUpload}
          className="sr-only"
          disabled={disabled}
        />
        <span className="upload-icon"><Upload className="w-5 h-5" /></span>
        <span className="upload-copy">
          <strong>Drop a file here, or browse</strong>
          <small>{acceptsMultichannel ? 'WAV · multichannel recommended' : 'WAV, MP3, FLAC or OGG'}</small>
        </span>
      </label>

      <div className="record-row">
        <span className="record-label">Or capture live</span>
        {!isRecording ? (
          <button type="button" onClick={startRecording} className="record-button" disabled={disabled}>
            <Mic className="w-4 h-4" />
            <span>Record microphone</span>
          </button>
        ) : (
          <button type="button" onClick={stopRecording} className="record-button recording" disabled={disabled}>
            <Square className="w-4 h-4 fill-current" />
            <span>Stop recording</span>
          </button>
        )}
      </div>

      {fileName && (
        <div className="selected-file">
          <div className="file-meta">
            <FileAudio className="w-4 h-4" />
            <span>{fileName}</span>
            <small>{formatFileSize(fileSize)}</small>
            <span className="ready-badge">READY</span>
            <button type="button" className="clear-audio" onClick={clearAudio} disabled={disabled} aria-label="Remove selected audio" title="Remove audio">
              <X className="w-4 h-4" />
            </button>
          </div>
          {audioUrl && <audio controls src={audioUrl} />}
        </div>
      )}
    </div>
  );
}