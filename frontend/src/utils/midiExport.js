const TICKS_PER_SECOND = 960; // 480 PPQ at 120 BPM

function variableLength(value) {
  let buffer = value & 0x7f;
  const bytes = [];
  while ((value >>= 7) > 0) {
    buffer <<= 8;
    buffer |= (value & 0x7f) | 0x80;
  }
  while (true) {
    bytes.push(buffer & 0xff);
    if (buffer & 0x80) buffer >>= 8;
    else break;
  }
  return bytes;
}

function textMetaEvent(text) {
  const encoded = Array.from(new TextEncoder().encode(text));
  return [0xff, 0x03, ...variableLength(encoded.length), ...encoded];
}

function makeTrack(name, notes, channel, program) {
  const events = [{ tick: 0, priority: -2, bytes: textMetaEvent(name) }];
  if (Number.isInteger(program)) {
    events.push({ tick: 0, priority: -1, bytes: [0xc0 | channel, program] });
  }

  notes.forEach((note) => {
    const pitch = Number(note.midi);
    const velocity = Math.min(127, Math.max(1, Math.round(Number(note.velocity) || 1)));
    const start = Math.max(0, Math.round(Number(note.start_sec) * TICKS_PER_SECOND));
    const end = Math.max(start + 1, Math.round(Number(note.end_sec) * TICKS_PER_SECOND));
    if (!Number.isInteger(pitch) || pitch < 0 || pitch > 127) return;
    events.push({ tick: end, priority: 0, bytes: [0x80 | channel, pitch, 0] });
    events.push({ tick: start, priority: 1, bytes: [0x90 | channel, pitch, velocity] });
  });

  events.sort((a, b) => a.tick - b.tick || a.priority - b.priority);
  const track = [];
  let previousTick = 0;
  for (const event of events) {
    track.push(...variableLength(event.tick - previousTick), ...event.bytes);
    previousTick = event.tick;
  }
  track.push(0x00, 0xff, 0x2f, 0x00);
  return track;
}

function conductorTrack() {
  return [
    ...variableLength(0), 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20, // quarter = 120
    ...variableLength(0), 0xff, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08, // 4/4
    ...variableLength(0), 0xff, 0x2f, 0x00,
  ];
}

function chunk(tag, payload) {
  const length = payload.length;
  return [
    ...Array.from(tag, (character) => character.charCodeAt(0)),
    (length >>> 24) & 0xff,
    (length >>> 16) & 0xff,
    (length >>> 8) & 0xff,
    length & 0xff,
    ...payload,
  ];
}

export function createMidiFile(notes) {
  const tracksByInstrument = new Map();
  for (const note of notes || []) {
    const instrument = note.instrument || 'Mix';
    if (!tracksByInstrument.has(instrument)) tracksByInstrument.set(instrument, []);
    tracksByInstrument.get(instrument).push(note);
  }

  const instruments = Array.from(tracksByInstrument.entries());
  const programs = { Piano: 0, Guitar: 24, Bass: 32, Vocals: 54, Other: 48 };
  const tracks = [conductorTrack(), ...instruments.map(([name, partNotes], index) => (
    makeTrack(name, partNotes, index % 9, programs[name])
  ))];
  const header = [0x00, 0x01, (tracks.length >>> 8) & 0xff, tracks.length & 0xff, 0x01, 0xe0];
  const file = [...chunk('MThd', header), ...tracks.flatMap((track) => chunk('MTrk', track))];
  return new Uint8Array(file);
}

export function downloadMidi(notes, filename = 'transcription.mid') {
  if (!Array.isArray(notes) || notes.length === 0) return;
  const blob = new Blob([createMidiFile(notes)], { type: 'audio/midi' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
