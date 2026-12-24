import test from 'node:test';
import assert from 'node:assert/strict';
import type { View } from '../src/internal';

test('active reset waits for old real terminal, fences old views and starts only latest player', async () => {
  const views: View[] = [];
  const diagnostics: Record<string, unknown>[] = [];
  const sockets: Socket[] = [];
  class Socket {
    static OPEN = 1;
    readyState = 1;
    sent: unknown[] = [];
    onopen?: () => void;
    onclose?: () => void;
    onmessage?: (message: {data: string}) => void;
    constructor() { sockets.push(this); }
    send(frame: unknown) { this.sent.push(frame); }
    close() { this.readyState = 3; }
    event(event: object) { this.onmessage?.({data: JSON.stringify(event)}); }
  }
  const workletMessages: Record<string, unknown>[] = [];
  const port: {
    onmessage?: (event: {data: object}) => void;
    postMessage: (message: Record<string, unknown>) => void;
  } = {postMessage: message => workletMessages.push(message)};
  const originalDebug = console.debug;
  const navigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {configurable: true, value: {
    mediaDevices: {getUserMedia: async () => ({getAudioTracks: () => [], getTracks: () => []})},
  }});
  Object.assign(globalThis, {
    WebSocket: Socket,
    window: globalThis,
    AudioContext: class {
      destination = {};
      audioWorklet = {addModule: async () => undefined};
      createMediaStreamSource() { return {connect() {}}; }
      async resume() {}
      async close() {}
      getOutputTimestamp() { return {}; }
    },
    AudioWorkletNode: class {
      port = port;
      connect() {}
      disconnect() {}
    },
    SUBTITLE_DIAGNOSTICS: true,
    chrome: {runtime: {
      getURL: (path: string) => path,
      onMessage: {addListener: () => undefined},
      sendMessage: async ({view}: {view: View}) => { views.push(view); },
    }},
  });
  console.debug = (_tag, body) => diagnostics.push(JSON.parse(body));
  try {
    const { Activation } = await import('../src/offscreen');
    const activation = new Activation({tabId: 1, activation: 'a'}, {token: 'test', profile_id: 'p'});
    const settle = async () => { await new Promise<void>(resolve => setImmediate(resolve)); };
    const ready = (ws: Socket, session_id: string) => {
      ws.onopen?.();
      ws.event({type: 'ready', session_id, version: 1, profile_id: 'p', language: 'zh-Hans'});
    };
    const delta = (ws: Socket, session_id: string) => ws.event({
      type: 'caption_delta', session_id, seq: 1, text_zh: '字幕', start_sample: 0, end_sample: 16,
    });
    await activation.open('stream');
    activation.update({serial: 1, version: 1, state: 'playing'});
    await settle();
    ready(sockets[0], 'old');
    delta(sockets[0], 'old');
    const frame = new ArrayBuffer(32);
    port.onmessage?.({data: {type: 'pcm', epoch: 1, frame}});
    assert.equal(sockets[0].sent.at(-1), frame);
    assert.ok(views.some(view => view.kind === 'caption_delta' && view.epoch === 1));
    activation.update({serial: 2, version: 2, state: 'seeking'});
    activation.update({serial: 3, version: 2, state: 'playing'});
    activation.update({serial: 4, version: 3, state: 'seeking'});
    activation.update({serial: 5, version: 3, state: 'playing'});
    await settle();
    assert.equal(sockets.length, 1);
    assert.equal(sockets[0].readyState, Socket.OPEN);
    assert.equal(sockets[0].sent.at(-1), '{"type":"cancel"}');
    const viewCount = views.length;
    port.onmessage?.({data: {type: 'pcm', epoch: 1, frame}});
    port.onmessage?.({data: {type: 'flushed', epoch: 1}});
    assert.equal(sockets[0].sent.at(-1), '{"type":"cancel"}');
    assert.equal(workletMessages.at(-1)?.type, 'discard');
    delta(sockets[0], 'old');
    sockets[0].event({type: 'caption_discard', session_id: 'old', seq: 1, reason: 'cancelled'});
    assert.equal(views.length, viewCount);
    assert.equal(sockets[0].readyState, Socket.OPEN);
    sockets[0].event({type: 'finished', session_id: 'old', accepted_samples: 16});
    await settle();
    assert.equal(sockets[0].readyState, 3);
    assert.equal(sockets.length, 2);
    assert.ok(diagnostics.some(row => row.stage === 'cancel_sent' && row.epoch === 1 && row.session_id === 'old'));
    assert.ok(diagnostics.some(row => row.stage === 'ws_received' && row.epoch === 1 &&
       row.session_id === 'old' && row.type === 'caption_discard' && row.seq === 1));
    ready(sockets[1], 'new');
    delta(sockets[1], 'new');
    assert.ok(views.some(view => view.kind === 'caption_delta' && view.epoch === 5 && view.playerSerial === 5));
    activation.stop();
    // Legacy server acknowledges unknown control with an error after explicit discard.
    sockets[1].event({type: 'caption_discard', session_id: 'new', seq: 1, reason: 'cancelled'});
    sockets[1].event({type: 'error', session_id: 'new', code: 'invalid_message'});
    assert.equal(sockets[1].readyState, 3);
    const replacement = new Activation({tabId: 2, activation: 'b'}, {token: 'test', profile_id: 'p'});
    await replacement.open('stream');
    replacement.update({serial: 1, version: 1, state: 'playing'});
    await settle();
    ready(sockets[2], 'replacement');
    replacement.update({serial: 2, version: 1, state: 'ended'});
    assert.equal(workletMessages.at(-1)?.type, 'finish');
    port.onmessage?.({data: {type: 'pcm', epoch: 1, frame}});
    port.onmessage?.({data: {type: 'flushed', epoch: 1}});
    assert.equal(sockets[2].sent.at(-1), '{"type":"finish"}');
    sockets[2].event({type: 'caption', session_id: 'replacement', seq: 1, text_zh: '字幕',
       start_sample: 0, end_sample: 16});
    sockets[2].event({type: 'finished', session_id: 'replacement', accepted_samples: 16});
    assert.ok(views.some(view => view.kind === 'caption' && view.activation === 'b'));
    assert.equal(sockets[2].readyState, 3);
    replacement.stop();
  } finally {
    if (navigatorDescriptor) Object.defineProperty(globalThis, 'navigator', navigatorDescriptor);

    console.debug = originalDebug;
  }
});
