import type { Owner, Player, View } from './internal';
import { displayError, loadCatalog, MAX_BUFFERED_BYTES, serverEvent, start, WS, type Settings } from './protocol';

declare const SUBTITLE_DIAGNOSTICS: boolean;

type TabAudio = MediaTrackConstraints & { mandatory: { chromeMediaSource: string; chromeMediaSourceId: string } };
type Payload<T> = T extends unknown ? Omit<T, keyof Owner | 'epoch' | 'playerSerial'> : never;

// The service lease is shared across activations, including a handoff to another tab.
let retiredAt = -Infinity;
let retiring: Promise<void> = Promise.resolve();
const RETIRE_TIMEOUT_MS = 3000;

type Connection = {
  ws: WebSocket; epoch: number; sessionId?: string; finishing: boolean; timer: number;
  diagnosed?: boolean; retire?: () => void;
};

export class Activation {
  private stream?: MediaStream;
  private context?: AudioContext;
  private worklet?: AudioWorkletNode;
  private epoch = 0;
  private closed = false;
  private playerSerial = 0;
  private profile?: Promise<string>;
  private current?: Player;
  private socket?: Connection;

  constructor(readonly owner: Owner, private readonly settings: Settings) {}

  private view(payload: Payload<View>) {
    void chrome.runtime.sendMessage({ to: 'worker', type: 'view',
      view: { ...this.owner, epoch: this.epoch, playerSerial: this.playerSerial, ...payload } }).catch(() => undefined);
  }

  async open(streamId: string) {
    const audio: TabAudio = { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } };
    const stream = await navigator.mediaDevices.getUserMedia({ audio, video: false });
    if (this.closed) { stream.getTracks().forEach(track => track.stop()); return; }
    this.stream = stream;
    for (const track of stream.getAudioTracks()) track.addEventListener('ended', () => this.stop('capture_failed'));
    const context = this.context = new AudioContext();
    const source = context.createMediaStreamSource(stream);
    source.connect(context.destination);
    await context.resume();
    await context.audioWorklet.addModule(chrome.runtime.getURL('worklet.js'));
    if (this.closed) return;
    const worklet = this.worklet = new AudioWorkletNode(context, 'subtitle-pcm', { outputChannelCount: [1] });
    source.connect(worklet);
    worklet.connect(context.destination);
    worklet.port.onmessage = ({ data }) => {
      const connection = this.socket;
      if (!connection?.sessionId || connection.epoch !== data.epoch || connection.ws.readyState !== WebSocket.OPEN) return;
      if (data.type === 'pcm' && data.frame instanceof ArrayBuffer) {
        if (connection.ws.bufferedAmount + data.frame.byteLength > MAX_BUFFERED_BYTES) this.stop('overloaded');
        else {
          connection.ws.send(data.frame);
          if (SUBTITLE_DIAGNOSTICS && !connection.diagnosed) {
            connection.diagnosed = true;
            const output = context.getOutputTimestamp();
            const firstInputT = output.contextTime !== undefined && output.performanceTime !== undefined
              ? performance.timeOrigin + output.performanceTime + (data.firstContextTime - output.contextTime) * 1000
              : undefined;
            console.debug('subtitle-diagnostic', JSON.stringify({ stage: 'first_pcm_sent',
              t: performance.timeOrigin + performance.now(), epoch: connection.epoch,
              session_id: connection.sessionId, sample_count: data.frame.byteLength / 2,
              estimated_first_input_t: firstInputT }));
          }
        }
      } else if (data.type === 'flushed' && connection.finishing) {
        connection.ws.send('{"type":"finish"}');
        clearTimeout(connection.timer);
        connection.timer = window.setTimeout(() => this.stop('drain_timeout'), 9000);
      }
    };
    worklet.onprocessorerror = () => this.stop('capture_failed');
  }

  private reset() {
    this.epoch++;
    const previous = this.socket;
    this.socket = undefined;
    if (previous) {
      clearTimeout(previous.timer);
      if (previous.sessionId && previous.ws.readyState === WebSocket.OPEN) {
        // Keep the old receiver alive for the terminal event, but never feed or render it.
        retiring = new Promise<void>(resolve => {
          previous.retire = () => {
            clearTimeout(previous.timer);
            previous.retire = undefined;
            previous.ws.close();
            retiredAt = performance.now();
            resolve();
          };
          previous.timer = window.setTimeout(() => previous.retire?.(), RETIRE_TIMEOUT_MS);
          try {
            previous.ws.send('{"type":"cancel"}');
            if (SUBTITLE_DIAGNOSTICS) {
              console.debug('subtitle-diagnostic', JSON.stringify({ stage: 'cancel_sent',
                t: performance.timeOrigin + performance.now(), epoch: previous.epoch,
                session_id: previous.sessionId }));
            }
          } catch { previous.retire(); }
        });
      } else {
        previous.ws.close();
        retiredAt = performance.now();
      }
    }
    this.worklet?.port.postMessage({ type: 'discard' });
    this.view({ kind: 'clear' });
    return Boolean(previous);
  }

  update(player: Player) {
    if (this.closed || (this.current && player.serial <= this.current.serial)) return;
    const previous = this.current;
    this.current = player;
    const changedVideo = previous?.version !== player.version;
    if (!changedVideo && player.state === 'ended') {
      const conn = this.socket;
      if (conn?.sessionId && !conn.finishing) {
        conn.finishing = true;
        this.worklet?.port.postMessage({ type: 'finish', epoch: conn.epoch });
        conn.timer = window.setTimeout(() => this.stop('drain_timeout'), 1500);
      } else if (conn && !conn.finishing) {
        this.reset();
      }
      return;
    }
    if (!changedVideo && player.state === previous?.state) return;
    this.playerSerial = player.serial;
    this.reset();
    if (player.state === 'playing') {
      const epoch = this.epoch;
      void retiring.then(() => {
        if (!this.closed && epoch === this.epoch && this.current?.state === 'playing') {
          void this.connect(epoch, performance.now() - retiredAt < 2000 ? 3 : 0);
        }
      });
    }
  }

  private async connect(epoch: number, busyRetries: number) {
    if (this.closed || epoch !== this.epoch || this.current?.state !== 'playing') return;
    try {
      this.view({ kind: 'status', text: '正在连接本地字幕服务…' });
      const token = this.settings.token!;
      this.profile ??= this.settings.profile_id
        ? Promise.resolve(this.settings.profile_id)
        : loadCatalog(token).then(catalog => catalog.default_profile_id);
      const profile = await this.profile;
      if (this.closed || epoch !== this.epoch || this.current?.state !== 'playing') return;
      const ws = new WebSocket(WS);
      const conn: Connection = { ws, epoch, finishing: false,
        timer: window.setTimeout(() => this.stop('service_unreachable'), 20000) };
      this.socket = conn;
      const current = () => !this.closed && this.socket === conn && this.epoch === epoch;
      ws.onopen = () => { if (current()) ws.send(JSON.stringify(start(profile, token))); };
      ws.onmessage = ({ data }) => {
        if (!current() && !conn.retire) return;
        const event = serverEvent(data);
        if (!event) {
          if (conn.retire) conn.retire();
          else this.stop('invalid_message');
          return;
        }
        if (conn.sessionId && event.session_id !== conn.sessionId &&
            !(event.type === 'error' && event.session_id === undefined)) return;
        if (SUBTITLE_DIAGNOSTICS && (event.type === 'ready' || event.type === 'caption' || event.type === 'caption_delta' || event.type === 'caption_discard' || event.type === 'finished')) {
          console.debug('subtitle-diagnostic', JSON.stringify({ stage: 'ws_received',
            t: performance.timeOrigin + performance.now(), epoch, ...event }));
        }
        if (conn.retire) {
          if (event.type === 'finished' || event.type === 'error') conn.retire();
          return;
        }
        if (event.type === 'error') {
          if (conn.sessionId && event.session_id !== conn.sessionId) return;
          if (event.code === 'busy' && busyRetries > 0 && !conn.sessionId) {
            clearTimeout(conn.timer);
            this.socket = undefined;
            ws.close();
            const delays = [700, 350, 150];
            const delay = delays[busyRetries - 1] ?? 350;
            setTimeout(() => {
              if (!this.closed && this.epoch === epoch) void this.connect(epoch, busyRetries - 1);
            }, delay);
          } else this.stop(event.code, event.reason);
          return;
        }
        if (event.type === 'ready') {
          if (conn.sessionId || event.profile_id !== profile) { this.stop('invalid_message'); return; }
          conn.sessionId = event.session_id;
          clearTimeout(conn.timer);
          this.view({ kind: 'ready', sessionId: event.session_id });
          this.worklet?.port.postMessage({ type: 'begin', epoch });
          return;
        }
        if (event.session_id !== conn.sessionId) return;
        if (event.type === 'caption_delta') this.view({ kind: 'caption_delta', cue: event });
        if (event.type === 'caption_discard') this.view({ kind: 'caption_discard', cue: event });
        if (event.type === 'caption') this.view({ kind: 'caption', cue: event });
        if (event.type === 'warning') this.view({ kind: 'status', text: displayError(event.code) });
        if (event.type === 'finished') {
          clearTimeout(conn.timer);
          this.socket = undefined;
          ws.close();
          retiredAt = performance.now();
        }
      };
      ws.onclose = () => {
        if (conn.retire) conn.retire();
        else if (current()) this.stop('service_unreachable');
      };
    } catch (error) {
      if (!this.closed && this.epoch === epoch) this.stop(error instanceof Error ? error.message : 'service_unreachable');
    }
  }

  stop(code?: string, reason?: string) {
    if (this.closed) return;
    this.closed = true;
    if (active === this) active = undefined;
    this.reset();
    this.worklet?.disconnect();
    this.stream?.getTracks().forEach(track => track.stop());
    if (this.context) void this.context.close().catch(() => undefined);
    this.view({ kind: 'stopped', text: code ? displayError(code, reason) : undefined });
  }
}

let active: Activation | undefined;
chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (msg?.to !== 'offscreen' || sender.id !== chrome.runtime.id || sender.tab) return;
  if (msg.type === 'owner') { reply(active?.owner ?? null); return; }
  if (msg.type === 'open') {
    active?.stop();
    const activation = active = new Activation({ tabId: msg.tabId, activation: msg.activation }, msg.settings);
    activation.open(msg.streamId).then(
      () => reply({ ok: active === activation }),
      () => { activation.stop('capture_failed'); reply({ ok: false, code: 'capture_failed' }); },
    );
    return true;
  }
  const target = active;
  if (target && target.owner.tabId === msg.tabId && target.owner.activation === msg.activation) {
    if (msg.type === 'stop') target.stop();
    if (msg.type === 'player') target.update(msg.player);
  }
  reply({ ok: true });
});
