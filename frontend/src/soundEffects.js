let audioContext;

const notes = {
  toggle: [520, 760],
  select: [420],
  upload: [540, 690],
  record: [360, 480],
  stop: [480, 360],
  start: [440, 620],
  success: [520, 660, 820],
  error: [260, 190],
};

export function playUiSound(type) {
  if (typeof window === 'undefined') return;

  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) return;
  audioContext ||= new AudioContextClass();

  if (audioContext.state === 'suspended') {
    audioContext.resume();
  }

  const frequencies = notes[type] || notes.select;
  const start = audioContext.currentTime;

  frequencies.forEach((frequency, index) => {
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    const noteStart = start + index * 0.075;
    oscillator.type = 'sine';
    oscillator.frequency.setValueAtTime(frequency, noteStart);
    gain.gain.setValueAtTime(0.0001, noteStart);
    gain.gain.exponentialRampToValueAtTime(0.035, noteStart + 0.018);
    gain.gain.exponentialRampToValueAtTime(0.0001, noteStart + 0.14);
    oscillator.connect(gain);
    gain.connect(audioContext.destination);
    oscillator.start(noteStart);
    oscillator.stop(noteStart + 0.15);
  });
}
