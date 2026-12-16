import assert from 'node:assert/strict';
import test from 'node:test';

import { createMidiFile } from '../src/utils/midiExport.js';

test('mix notes export with a neutral track name and no guessed instrument program', () => {
  const midi = createMidiFile([
    {
      instrument: 'Mix',
      midi: 60,
      velocity: 90,
      start_sec: 0,
      end_sec: 1,
    },
  ]);
  const bytes = Array.from(midi);
  const text = new TextDecoder().decode(midi);

  assert.match(text, /Mix/);
  assert.equal(bytes.some((byte, index) => byte === 0xc0 && bytes[index + 1] === 0), false);
});

test('notes without an instrument label default to a neutral mix track', () => {
  const midi = createMidiFile([
    { midi: 60, velocity: 90, start_sec: 0, end_sec: 1 },
  ]);

  assert.match(new TextDecoder().decode(midi), /Mix/);
});
