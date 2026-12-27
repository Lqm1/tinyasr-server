import assert from 'node:assert/strict';
import { createReadStream, readFileSync } from 'node:fs';
import { createOpenAI } from '@ai-sdk/openai';
import { transcribe } from 'ai';
import OpenAI from 'openai';

const audio = process.argv[2];
const options = {
  baseURL: process.env.OPENAI_BASE_URL,
  apiKey: process.env.OPENAI_API_KEY,
};
assert.ok(options.baseURL && options.apiKey);

const client = new OpenAI({ ...options, maxRetries: 0 });
const result = await client.audio.transcriptions.create({
  model: 'tinyasr',
  file: createReadStream(audio),
  language: 'en',
});
assert.match(result.text, /your country/i);

const provider = createOpenAI(options);
const transcript = await transcribe({
  model: provider.transcription('whisper-1'),
  audio: readFileSync(audio),
  providerOptions: {
    openai: {
      responseFormat: 'verbose_json',
      timestampGranularities: ['segment', 'word'],
    },
  },
  maxRetries: 0,
});
assert.equal(transcript.text, result.text);
assert.equal(transcript.language, 'en');
assert.ok(transcript.segments.length > 0);
assert.ok(transcript.words.length > 0);
assert.ok(transcript.durationInSeconds > 10);
