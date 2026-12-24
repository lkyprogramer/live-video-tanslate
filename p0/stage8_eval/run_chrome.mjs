// Stage 8 Parameterized Real Chrome Runner
// Reads frozen manifest.json; never overrides manifest fields; writes exclusively to manifest.execution.output_dir.
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { createReadStream, createWriteStream, existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as sleep } from 'node:timers/promises';

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--manifest') out.manifest = argv[++i];
    else if (a === '--arm') out.arm = argv[++i];
    else if (a === '--out') out.out = argv[++i];
    else if (a === '--duration-s') out.durationS = Number(argv[++i]);
    else if (a === '--soak-interactive-s') out.soakInteractiveS = Number(argv[++i]);
    else throw Error(`Unknown argument: ${a}`);
  }
  if (!out.manifest) throw Error('Missing required --manifest <path>');
  return out;
}

const args = parseArgs(process.argv.slice(2));
const ROOT = resolve(import.meta.dirname, '../..');
const ENGINE_ROOT = process.env.ENGINE_ROOT ? resolve(process.env.ENGINE_ROOT) : ROOT;
const manifestPath = resolve(args.manifest);
const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));

if (manifest.template_only === true) {
  console.error('Refusing template_only manifest');
  process.exit(2);
}
if (args.arm !== undefined && args.arm !== manifest.arm?.arm_id) {
  console.error(`--arm=${args.arm} disagrees with manifest.arm.arm_id=${manifest.arm?.arm_id}`);
  process.exit(2);
}
if (!manifest.execution?.output_dir) throw Error('Manifest is missing execution.output_dir');
const outDir = resolve(manifest.execution.output_dir);
if (args.out !== undefined && resolve(args.out) !== outDir) {
  console.error(`--out=${resolve(args.out)} disagrees with manifest.execution.output_dir=${outDir}`);
  process.exit(2);
}
if (
  outDir.includes('stage6-ep01-2026-11-26') ||
  outDir.includes('stage6-ep01-20261126') ||
  outDir.includes('docs/experiments/stage6')
) {
  console.error(`Refusing to write inside Stage 6 archive directory: ${outDir}`);
  process.exit(2);
}
const manifestDur = manifest.execution?.duration_s;
if (args.durationS !== undefined && Number(manifestDur) !== args.durationS) {
  console.error(`--duration-s=${args.durationS} disagrees with manifest.execution.duration_s=${manifestDur}`);
  process.exit(2);
}
const manifestInteractiveS = manifest.arm?.parameters?.soak_interactive_s;
if (args.soakInteractiveS !== undefined && Number(manifestInteractiveS || 0) !== args.soakInteractiveS) {
  console.error(`--soak-interactive-s=${args.soakInteractiveS} disagrees with manifest.arm.parameters.soak_interactive_s=${manifestInteractiveS}`);
  process.exit(2);
}

const MAX_PLAY_S = Number(manifestDur || 0);
const SOAK_INTERACTIVE_S = Number(manifestInteractiveS || 0);
const BASELINE_ROLE = manifest.arm?.baseline_role || 'corrected';
const SUBTITLES_OFF = BASELINE_ROLE === 'subtitles_off';
const PROFILE_ID = process.env.TEST_PROFILE || 'm1-pro-nemo';
const PYTHON_BIN = process.env.PYTHON_BIN || join(ROOT, 'engine/.venv/bin/python');
const CACHE_ROOT = process.env.MODEL_CACHE_ROOT || join(ROOT, '.model-cache');
const CHROME_BIN = process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const thresholdsBytes = await readFile(manifest.thresholds.path);
const thresholds = JSON.parse(thresholdsBytes);
if (createHash('sha256').update(thresholdsBytes).digest('hex') !== manifest.thresholds.sha256) {
  throw Error('Threshold file disagrees with the frozen manifest hash');
}
const startingMemory = systemMemory();

async function hashFile(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}

const runnerSha = await hashFile(fileURLToPath(import.meta.url));
const expectedRunnerSha = manifest.arm?.parameters?.runner_sha256;
if (expectedRunnerSha !== undefined && runnerSha !== expectedRunnerSha) {
  throw Error('Executing Chrome runner disagrees with the frozen manifest hash');
}
await mkdir(outDir, { recursive: true });
if (existsSync(join(outDir, 'chrome_run_summary.json'))) throw Error('Choose a new output directory for each run');
await writeFile(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
if (startingMemory.memory_pressure !== 1 || startingMemory.swap_used_mib === null) {
  await writeFile(join(outDir, 'chrome_run_failure.json'), JSON.stringify({
    run_id: manifest.run_id, status: 'BLOCKED', starting_memory: startingMemory,
    error: 'Playback preflight requires normal memory pressure and readable swap',
  }, null, 2) + '\n');
  process.exit(2);
}
const scratchDir = await mkdtemp(join(tmpdir(), 'stage8-chrome-'));
const extDir = process.env.EXT_DIAG_DIR || join(scratchDir, 'ext-diag');
if (!SUBTITLES_OFF && !process.env.EXT_DIAG_DIR) {
  execFileSync('node', ['build.mjs'], {
    cwd: join(ENGINE_ROOT, 'extension'),
    env: { ...process.env, SUBTITLE_DIAGNOSTIC_DIST: extDir },
    stdio: 'inherit',
  });
}

let mediaPath = manifest.data?.media_path;
if (!mediaPath || !existsSync(mediaPath)) {
  console.error(`Media file missing: ${mediaPath}`);
  await rm(scratchDir, { recursive: true, force: true });
  process.exit(2);
}
if (await hashFile(mediaPath) !== manifest.data.media_sha256) throw Error('Source media disagrees with the manifest');
if (MAX_PLAY_S > 0 || !mediaPath.toLowerCase().endsWith('.mp4')) {
  const remuxMp4 = join(scratchDir, 'media.mp4');
  const ffArgs = ['-v', 'error', '-y', '-i', mediaPath, '-map', '0:v:0',
    '-map', manifest.data.audio_track || '0:a:0'];
  // A real media EOF exercises the extension's audio flush and protocol drain.
  if (MAX_PLAY_S > 0) ffArgs.push('-t', String(MAX_PLAY_S));
  ffArgs.push('-c', 'copy', '-movflags', '+faststart', remuxMp4);
  execFileSync('ffmpeg', ffArgs, { stdio: 'inherit' });
  mediaPath = remuxMp4;
}
const videoLen = (await stat(mediaPath)).size;
const playbackMediaSha = await hashFile(mediaPath);

function serveVideo(req, res) {
  const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
  const start = range ? +range[1] : 0;
  const end = range?.[2] ? Math.min(+range[2], videoLen - 1) : videoLen - 1;
  const headers = {
    'Content-Type': 'video/mp4',
    'Accept-Ranges': 'bytes',
    'Content-Length': end - start + 1,
  };
  if (range) headers['Content-Range'] = `bytes ${start}-${end}/${videoLen}`;
  res.writeHead(range ? 206 : 200, headers);
  const media = createReadStream(mediaPath, { start, end });
  res.on('close', () => media.destroy());
  media.pipe(res);
}

const site = createServer((req, res) => {
  const reqPath = (req.url || '/').split('?')[0];
  if (reqPath === '/media.mp4' || (SOAK_INTERACTIVE_S > 0 && reqPath === '/media2.mp4')) return serveVideo(req, res);
  res.setHeader('Content-Type', 'text/html; charset=utf-8');
  res.end(`<!doctype html><html><head><title>Stage 8 Chrome Harness</title></head>
    <body style="margin:0;background:#111;display:flex;justify-content:center;align-items:center;height:100vh;">
      <video id="v" style="width:100%;max-height:100vh;" controls preload="auto" src="/media.mp4"></video>
    </body></html>`);
});
await new Promise((r) => site.listen(0, '127.0.0.1', r));
const baseUrl = `http://127.0.0.1:${site.address().port}`;

const chromeProfile = join(scratchDir, 'chrome-profile');
const chrome = spawn(CHROME_BIN, [
  '--remote-debugging-pipe',
  '--enable-unsafe-extension-debugging',
  '--user-data-dir=' + chromeProfile,
  '--no-first-run',
  '--no-default-browser-check',
  '--disable-background-networking',
  '--autoplay-policy=no-user-gesture-required',
  '--disable-renderer-backgrounding',
  '--disable-background-timer-throttling',
  '--disable-backgrounding-occluded-windows',
  '--disable-features=CalculateNativeWinOcclusion',
  '--window-size=1440,900',
  'about:blank',
], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });

const cdpDiagStream = createWriteStream(join(outDir, 'cdp_diagnostics.jsonl'));
const domEventsStream = createWriteStream(join(outDir, 'dom_events.jsonl'));
const clockAnchorsStream = createWriteStream(join(outDir, 'clock_anchors.jsonl'));
const procSamplesStream = createWriteStream(join(outDir, 'proc_samples.jsonl'));
const lifecycleStream = createWriteStream(join(outDir, 'websocket_lifecycle.jsonl'));
const capturedPcmStream = createWriteStream(join(outDir, 'captured_pcm.jsonl'), { mode: 0o600 });
const playbackTicksStream = createWriteStream(join(outDir, 'playback_ticks.jsonl'));
const interactiveEventsStream = SOAK_INTERACTIVE_S > 0 ? createWriteStream(join(outDir, 'interactive_events.jsonl')) : null;
let clockAnchorsCount = 0;

const calls = new Map();
const targetSessions = new Map();
const sockets = new Map();
const visibleCues = [];
const readySessions = [];
const statusErrorMessages = [];
const diagCounts = {
  first_pcm_sent: 0,
  cancel_sent: 0,
  ws_received: 0,
  dom_visible: 0,
  dom_update: 0,
  dom_removed: 0,
};
const domKindCounts = { preview: 0, final_token_stream: 0, final: 0, unknown: 0 };
const domEventCounts = { total: 0, streaming: 0, final: 0, status: 0, empty: 0 };
let nextId = 0;
let pending = '';

function observeSocket(event) {
  const p = event.params;
  const networkId = `${event.sessionId}:${p.requestId}`;
  if (event.method === 'Network.webSocketCreated') {
    if (p.url === 'ws://127.0.0.1:18765/v1/captions') {
      sockets.set(networkId, { pcms: 0, finals: [], terminalSeqs: new Set(), errors: [], frameErrors: [],
        protocolErrors: 0, duplicateTerminals: 0 });
    }
    return;
  }
  const socket = sockets.get(networkId);
  if (!socket) return;
  const write = (row) => {
    const record = { request_id: networkId, t_monotonic_s: p.timestamp, ...row };
    lifecycleStream.write(JSON.stringify(record) + '\n');
  };
  if (event.method === 'Network.webSocketClosed') {
    socket.closed = true;
    write({ type: 'socket_closed' });
  } else if (event.method === 'Network.webSocketFrameError') {
    socket.frameErrors.push(p.errorMessage);
    write({ type: 'frame_error', message: p.errorMessage });
  } else if (event.method === 'Network.webSocketFrameSent' && p.response.opcode === 2) {
    socket.pcms++;
    capturedPcmStream.write(JSON.stringify({
      request_id: networkId, session_id: socket.sessionId, pcm_b64: p.response.payloadData,
    }) + '\n');
  } else if (event.method === 'Network.webSocketFrameSent' && p.response.opcode === 1 && socket.sessionId) {
    // The initial handshake contains credentials. Record only the known cancellation control.
    if (p.response.payloadData === '{"type":"cancel"}') {
      write({ type: 'cancel', session_id: socket.sessionId });
    }
  } else if (event.method === 'Network.webSocketFrameReceived' && p.response.opcode === 1) {
    let frame;
    try { frame = JSON.parse(p.response.payloadData); }
    catch {
      socket.protocolErrors++;
      write({ type: 'malformed_protocol_frame' });
      return;
    }
    if (frame.type === 'caption' || frame.type === 'caption_discard') {
      if (socket.terminalSeqs.has(frame.seq)) socket.duplicateTerminals++;
      socket.terminalSeqs.add(frame.seq);
    }
    switch (frame.type) {
      case 'ready': socket.sessionId = frame.session_id; break;
      case 'caption': socket.finals.push(frame.seq); break;
      case 'finished': socket.finished = true; break;
      case 'error': socket.errors.push(frame.code); break;
    }
    write({ type: frame.type, session_id: frame.session_id, seq: frame.seq, code: frame.code,
      reason: frame.type === 'caption_discard' ? frame.reason : undefined,
      text_zh: frame.type === 'caption' ? frame.text_zh : undefined,
      start_sample: frame.start_sample, end_sample: frame.end_sample, delta_kind: frame.delta_kind });
  }
}

function cdp(method, params = {}, sessionId = undefined, timeoutMs = 20000) {
  return new Promise((resolvePromise, rejectPromise) => {
    const id = ++nextId;
    const timer = setTimeout(() => {
      calls.delete(id);
      rejectPromise(Error(`${method} timeout`));
    }, timeoutMs);
    calls.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
    chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + '\0');
  });
}

chrome.stdio[4].setEncoding('utf8').on('data', (chunk) => {
  pending += chunk;
  for (let end; (end = pending.indexOf('\0')) >= 0;) {
    const event = JSON.parse(pending.slice(0, end));
    pending = pending.slice(end + 1);
    if (event.method === 'Target.attachedToTarget' && event.params?.sessionId) {
      const tid = event.params.targetInfo?.targetId;
      const sid = event.params.sessionId;
      if (tid && !targetSessions.has(tid)) {
        targetSessions.set(tid, sid);
        cdp('Runtime.enable', {}, sid).catch(() => {});
      }
    } else if (event.method?.startsWith('Network.webSocket')) {
      observeSocket(event);
    } else if (event.method === 'Runtime.consoleAPICalled' && event.params?.args?.length >= 2) {
      const tag = event.params.args[0]?.value;
      const raw = event.params.args[1]?.value;
      if (typeof raw === 'string') {
        if (tag === 'subtitle-diagnostic') {
          cdpDiagStream.write(raw + '\n');
          try {
            const obj = JSON.parse(raw);
            if (obj.stage && Object.hasOwn(diagCounts, obj.stage)) diagCounts[obj.stage]++;
            if (obj.stage === 'ws_received' && obj.type === 'ready') readySessions.push(obj);
            if (obj.stage === 'dom_visible' || obj.stage === 'dom_update') {
              visibleCues.push(obj);
              const k = obj.kind || 'unknown';
              domKindCounts[k] = (domKindCounts[k] || 0) + 1;
            }
          } catch {}
        } else if (tag === 'stage8-dom-event') {
          domEventsStream.write(raw + '\n');
          domEventCounts.total++;
          try {
            const obj = JSON.parse(raw);
            if (obj.is_status) {
              domEventCounts.status++;
              if (obj.text_zh && obj.text_zh !== '正在连接本地字幕服务…') {
                statusErrorMessages.push(obj.text_zh);
              }
            }
            else if (!obj.text_zh) domEventCounts.empty++;
            else if (obj.is_streaming) domEventCounts.streaming++;
            else domEventCounts.final++;
          } catch {}
        }
      }
    }
    const call = calls.get(event.id);
    if (call) {
      calls.delete(event.id);
      clearTimeout(call.timer);
      event.error ? call.reject(Error(event.error.message)) : call.resolve(event.result);
    }
  }
});

async function openTab(url) {
  const { targetId } = await cdp('Target.createTarget', { url });
  await sleep(50);
  let sessionId = targetSessions.get(targetId);
  if (!sessionId) {
    const res = await cdp('Target.attachToTarget', { targetId, flatten: true });
    sessionId = targetSessions.get(targetId) || res.sessionId;
    targetSessions.set(targetId, sessionId);
  }
  await cdp('Runtime.enable', {}, sessionId);
  return { targetId, sessionId };
}

async function ensureOffscreenRuntimeEnabled(extId) {
  const { targetInfos } = await cdp('Target.getTargets', {});
  for (const t of targetInfos) {
    if (t.url === `chrome-extension://${extId}/offscreen.html`) {
      let sid = targetSessions.get(t.targetId);
      if (!sid) {
        const { sessionId } = await cdp('Target.attachToTarget', { targetId: t.targetId, flatten: true });
        sid = targetSessions.get(t.targetId) || sessionId;
        targetSessions.set(t.targetId, sid);
      }
      await cdp('Runtime.enable', {}, sid);
      await cdp('Network.enable', {}, sid);
      return true;
    }
  }
  return false;
}

async function evaluate(tab, expression, userGesture = false) {
  const res = await cdp('Runtime.evaluate', { expression, userGesture, returnByValue: true, awaitPromise: true }, tab.sessionId);
  if (res.exceptionDetails) throw Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
  return res.result.value;
}

async function until(fn, timeoutMs, name) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    const v = await fn();
    if (v) return v;
    await sleep(150);
  }
  throw Error(`${name} timeout`);
}

function systemMemory() {
  try {
    const report = execFileSync('/usr/sbin/sysctl', ['vm.swapusage', 'kern.memorystatus_vm_pressure_level'], {
      encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'],
    });
    const swap = /\bused\s*=\s*([\d.]+)([KMGT])/.exec(report);
    const level = /kern\.memorystatus_vm_pressure_level:\s*([124])\b/.exec(report);
    return {
      swap_used_mib: swap ? Number(swap[1]) * { K: 1 / 1024, M: 1, G: 1024, T: 1024 ** 2 }[swap[2]] : null,
      // The sysctl exports dispatch pressure flags: normal=1, warning=2, critical=4.
      memory_pressure: level ? Number(level[1]) : null,
    };
  } catch {
    return { swap_used_mib: null, memory_pressure: null };
  }
}

function startProcSampler(srvPid, chromePid) {
  let stop = false;
  const samples = [];
  let warningSince = startingMemory.memory_pressure > 1 ? performance.now() : null;
  let maxSwapGrowth = startingMemory.swap_used_mib === null ? null : 0;
  let abortReason = null;
  let completeMemory = startingMemory.swap_used_mib !== null && startingMemory.memory_pressure !== null;
  const timer = (async () => {
    while (!stop) {
      const row = { t_ms: Date.now(), ...systemMemory() };
      const sampleAt = performance.now();
      if (row.memory_pressure > 1) {
        warningSince ??= sampleAt;
        if (sampleAt - warningSince >= thresholds.resources.yellow_or_red_pressure_stop_s * 1000) {
          abortReason ??= 'sustained_memory_pressure';
        }
      } else {
        warningSince = null;
      }
      if (row.swap_used_mib !== null && maxSwapGrowth !== null) {
        maxSwapGrowth = Math.max(maxSwapGrowth, row.swap_used_mib - startingMemory.swap_used_mib);
        if (maxSwapGrowth > thresholds.resources.swap_growth_stop_mib) abortReason ??= 'swap_growth';
      }
      completeMemory &&= row.swap_used_mib !== null && row.memory_pressure !== null;
      try {
        const out = execFileSync('ps', ['-axo', 'pid=,ppid=,rss=,%cpu=,comm='], { encoding: 'utf8' });
        const rows = out.trim().split('\n').map((ln) => {
          const m = ln.trim().match(/^(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(.+)$/);
          return m ? { pid: +m[1], ppid: +m[2], rss_kb: +m[3], cpu: +m[4], comm: m[5] } : null;
        }).filter(Boolean);
        const srv = srvPid ? rows.find((r) => r.pid === srvPid) : null;
        const chromeFamily = new Set([chromePid]);
        for (let prevSize = 0; prevSize !== chromeFamily.size;) {
          prevSize = chromeFamily.size;
          for (const row of rows) if (chromeFamily.has(row.ppid)) chromeFamily.add(row.pid);
        }
        const chromeRows = rows.filter((r) => chromeFamily.has(r.pid));
        Object.assign(row, {
          srv_rss_mib: srv ? +(srv.rss_kb / 1024).toFixed(1) : 0,
          srv_cpu_pct: srv ? srv.cpu : 0,
          chrome_rss_mib: +chromeRows.reduce((s, x) => s + x.rss_kb / 1024, 0).toFixed(1),
          chrome_cpu_pct: +chromeRows.reduce((s, x) => s + x.cpu, 0).toFixed(1),
        });
      } catch {}
      samples.push(row);
      procSamplesStream.write(JSON.stringify(row) + '\n');
      await sleep(1000);
    }
  })();
  return {
    stop: async () => {
      stop = true;
      await timer;
      return samples;
    },
    samples,
    resourceStatus: () => ({
      starting_memory: startingMemory,
      swap_growth_mib: completeMemory ? +maxSwapGrowth.toFixed(2) : null,
      resource_abort: abortReason ? true : completeMemory ? false : null,
      resource_abort_reason: abortReason,
    }),
  };
}

async function installStage8DomProbe(tab) {
  await evaluate(tab, `(() => {
    if (window.__stage8ProbeInstalled) return;
    window.__stage8ProbeInstalled = true;
    window.__stage8Seq = 0;
    const v = document.querySelector('video');
    const observedShadows = new WeakSet();
    let lastSig = '';

    function emitDom(shadow) {
      const lbl = shadow.querySelector('span[data-current]');
      const prev = shadow.querySelector('span[data-prev]');
      if (!lbl) return;
      const text = (lbl.textContent || '').trim();
      const isStreaming = lbl.hasAttribute('data-streaming');
      const isStatus = lbl.hasAttribute('data-status');
      const prevText = (prev?.textContent || '').trim();
      const sig = text + '|' + (isStreaming ? '1' : '0') + '|' + (isStatus ? '1' : '0');
      if (sig === lastSig) return;
      lastSig = sig;
      const seqIdx = ++window.__stage8Seq;
      const tMut = performance.timeOrigin + performance.now();
      const mediaMut = Number(v.currentTime.toFixed(3));
      requestAnimationFrame(() => {
        const tPaint = performance.timeOrigin + performance.now();
        console.debug('stage8-dom-event', JSON.stringify({
          seq_idx: seqIdx,
          t_mut_ms: tMut,
          t_paint_ms: tPaint,
          media_time_mut: mediaMut,
          media_time_paint: Number(v.currentTime.toFixed(3)),
          paused: v.paused,
          playback_rate: v.playbackRate,
          is_streaming: isStreaming,
          is_status: isStatus,
          text_zh: text,
          prev_zh: prevText,
        }));
      });
    }

    function attachHost(host) {
      const sr = host?.shadowRoot;
      if (!sr || observedShadows.has(sr)) return;
      observedShadows.add(sr);
      const mo = new MutationObserver(() => emitDom(sr));
      mo.observe(sr, {
        childList: true,
        characterData: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['data-streaming', 'data-status'],
      });
      emitDom(sr);
    }

    const docMo = new MutationObserver(() => {
      for (const h of document.querySelectorAll('div[data-local-video-subtitle]')) attachHost(h);
    });
    docMo.observe(document.documentElement, { childList: true, subtree: true });
    setInterval(() => {
      for (const h of document.querySelectorAll('div[data-local-video-subtitle]')) attachHost(h);
    }, 500);

    const anchors = window.__stage8Anchors = [];
    function sampleClock() {
      const q = v.getVideoPlaybackQuality();
      const now = performance.now();
      anchors.push({
        t_ms: performance.timeOrigin + now,
        perf_now_ms: now,
        media_time: Number(v.currentTime.toFixed(4)),
        paused: v.paused,
        seeking: v.seeking,
        ended: v.ended,
        playback_rate: v.playbackRate,
        total_frames: q.totalVideoFrames,
        dropped_frames: q.droppedVideoFrames,
      });
      requestAnimationFrame(sampleClock);
    }
    requestAnimationFrame(sampleClock);
  })()`);
}

function summarizeLifecycle() {
  const sessions = [...sockets.values()];
  if (!sessions.some((socket) => socket.sessionId && socket.pcms > 0)) return null;
  const activeSessions = sessions.filter((socket) => socket.sessionId && socket.pcms > 0);
  const finals = visibleCues.filter((cue) => cue.kind === 'final');
  const finalKeys = new Set(finals.map((cue) => `${cue.session_id}:${cue.seq}`));
  const socketsBySession = new Map(activeSessions.map((socket) => [socket.sessionId, socket]));
  const hiddenFinals = activeSessions.reduce((total, socket) => total + socket.finals.filter((seq) =>
    !finalKeys.has(`${socket.sessionId}:${seq}`)).length, 0);
  const missingTerminalKeys = new Set();
  const resetInterruptedPreviews = new Set();
  const nonBusyCount = (sock) => sock.errors.filter((code) => code !== 'busy').length;
  const maxTerminalSeqBySession = new Map();
  for (const sock of activeSessions) {
    let maxSeq = 0;
    for (const seq of sock.terminalSeqs) if (seq > maxSeq) maxSeq = seq;
    maxTerminalSeqBySession.set(sock.sessionId, maxSeq);
  }
  for (const cue of visibleCues) {
    if (cue.kind === 'final') continue;
    const sock = socketsBySession.get(cue.session_id);
    if (!sock?.terminalSeqs.has(cue.seq)) {
      const k = `${cue.session_id}:${cue.seq}`;
      const maxTerm = maxTerminalSeqBySession.get(cue.session_id) ?? 0;
      if (
        SOAK_INTERACTIVE_S > 0 &&
        sock &&
        sock.closed &&
        !sock.finished &&
        sock.frameErrors.length === 0 &&
        nonBusyCount(sock) === 0 &&
        cue.seq > maxTerm
      ) {
        resetInterruptedPreviews.add(k);
      } else {
        missingTerminalKeys.add(k);
      }
    }
  }
  let oldEpochCommits = 0;
  let outOfOrderFinals = activeSessions.reduce((sum, socket) => sum + socket.finals.filter((seq, idx) =>
    idx > 0 && seq <= socket.finals[idx - 1]).length, 0);
  const lastFinalSeqs = new Map();
  for (const final of finals) {
    const current = readySessions.findLast((ready) => ready.t <= final.t);
    if (!current || current.session_id !== final.session_id || current.epoch !== final.epoch) oldEpochCommits++;
    if (lastFinalSeqs.has(final.session_id) && final.seq <= lastFinalSeqs.get(final.session_id)) outOfOrderFinals++;
    lastFinalSeqs.set(final.session_id, final.seq);
  }
  const busyErrors = sessions.reduce((sum, socket) => sum + socket.errors.filter((c) => c === 'busy').length, 0);
  const nonBusyErrors = sessions.reduce((sum, socket) => sum + nonBusyCount(socket), 0);
  const frameErrors = sessions.reduce((sum, socket) => sum + socket.frameErrors.length, 0);
  if (SOAK_INTERACTIVE_S > 0) {
    const lastActive = activeSessions[activeSessions.length - 1];
    const lastActiveNoSubtitles = Boolean(
      lastActive &&
      lastActive.pcms > 80 &&
      lastActive.finals.length === 0 &&
      !visibleCues.some((cue) => cue.session_id === lastActive.sessionId),
    );
    return {
      new_disconnects: sessions.filter((socket) => socket.frameErrors.length > 0 || nonBusyCount(socket) > 0).length,
      client_closed_sessions: sessions.filter((socket) => socket.closed && !socket.finished).length,
      new_overloads: sessions.flatMap((socket) => socket.errors).filter((code) => code === 'overloaded').length,
      old_epoch_commits: readySessions.length > 0 ? oldEpochCommits : null,
      hidden_finals: hiddenFinals,
      reset_interrupted_previews: resetInterruptedPreviews.size,
      silent_final_drops: hiddenFinals + missingTerminalKeys.size,
      out_of_order_final_accepts: outOfOrderFinals,
      duplicate_cue_terminals: sessions.reduce((sum, socket) => sum + socket.duplicateTerminals, 0),
      protocol_decode_errors: sessions.reduce((sum, socket) => sum + socket.protocolErrors, 0),
      backend_errors: sessions.reduce((sum, socket) => sum + socket.errors.length, 0),
      busy_errors: busyErrors,
      non_busy_backend_errors: nonBusyErrors,
      frame_errors: frameErrors,
      total_sessions: activeSessions.length,
      extension_stopped_with_error: statusErrorMessages.length > 0 || lastActiveNoSubtitles,
      status_error_messages: statusErrorMessages.slice(0, 10),
      ws_finals: activeSessions.reduce((sum, socket) => sum + socket.finals.length, 0),
      dom_finals: finals.length,
      drain_finished: null,
      captured_pcm_frames: sessions.reduce((sum, socket) => sum + socket.pcms, 0),
    };
  }
  return {
    new_disconnects: sessions.filter((socket) => (socket.closed || socket.frameErrors.length > 0) && !socket.finished).length,
    new_overloads: sessions.flatMap((socket) => socket.errors).filter((code) => code === 'overloaded').length,
    old_epoch_commits: readySessions.length > 0 ? oldEpochCommits : null,
    silent_final_drops: hiddenFinals + missingTerminalKeys.size,
    out_of_order_final_accepts: outOfOrderFinals,
    duplicate_cue_terminals: sessions.reduce((sum, socket) => sum + socket.duplicateTerminals, 0),
    protocol_decode_errors: sessions.reduce((sum, socket) => sum + socket.protocolErrors, 0),
    backend_errors: sessions.reduce((sum, socket) => sum + socket.errors.length, 0),
    ws_finals: sessions.reduce((sum, socket) => sum + socket.finals.length, 0),
    dom_finals: finals.length,
    drain_finished: sessions.length === 1 && sessions[0].finished === true,
    captured_pcm_frames: sessions.reduce((sum, socket) => sum + socket.pcms, 0),
  };
}

let service;
let srvLog;
let extId;
let extTarget;
let sampler;
const summary = {
  schema_version: 'stage8-chrome-summary-v1',
  run_id: manifest.run_id,
  experiment_id: manifest.experiment_id,
  arm_id: manifest.arm?.arm_id,
  baseline_role: BASELINE_ROLE,
  profile_id: PROFILE_ID,
  duration_s: MAX_PLAY_S,
  output_dir: outDir,
  playback_media_sha256: playbackMediaSha,
  runner_sha256: runnerSha,
};

try {
  await cdp('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
  summary.chrome = (await cdp('Browser.getVersion')).product;
  summary.engine_source = {};
  for (const name of ['config', 'local_pipeline']) {
    const path = await realpath(join(ENGINE_ROOT, 'engine/src/subtitle_service', name + '.py'));
    summary.engine_source[name] = { path, sha256: await hashFile(path) };
  }
  if (SUBTITLES_OFF) {
    // No local service or extension is launched for the off control.
    const profilePath = manifest.bundle?.profile_path;
    if (!profilePath || await hashFile(profilePath) !== manifest.bundle.profile_sha256) {
      throw Error('Control profile source disagrees with the frozen manifest hash');
    }
    summary.control_mode = 'subtitles_off';
  }

  if (!SUBTITLES_OFF) {
    const loadedExt = await cdp('Extensions.loadUnpacked', { path: extDir });
    extId = loadedExt.id;
    summary.extension_id = extId;
    const extArtifacts = await Promise.all((await readdir(extDir)).sort().map(async (name) =>
      [name, await hashFile(join(extDir, name))]));
    summary.extension_sha256 = createHash('sha256').update(JSON.stringify(extArtifacts)).digest('hex');
    const expectedBuiltExtension = manifest.arm.parameters?.diagnostic_extension_sha256;
    if (expectedBuiltExtension && summary.extension_sha256 !== expectedBuiltExtension) {
      throw Error('Diagnostic extension disagrees with the frozen manifest hash');
    }

    const profileSrcPath = manifest.bundle?.profile_path || join(ROOT, 'engine/config/profiles.example.toml');
    const baseToml = await readFile(profileSrcPath, 'utf8');
    if (createHash('sha256').update(baseToml).digest('hex') !== manifest.bundle.profile_sha256) {
      throw Error('Profile source disagrees with the frozen manifest hash');
    }
    const tempToml = baseToml
      .replace(/allowed_origin = "[^"]*"/, `allowed_origin = "chrome-extension://${extId}"`)
      .replace(/cache_root = "[^"]*"/, `cache_root = ${JSON.stringify(CACHE_ROOT)}`);
    const tempTomlPath = join(outDir, 'profiles.toml');
    await writeFile(tempTomlPath, tempToml);
    summary.effective_profile_sha256 = await hashFile(tempTomlPath);
    summary.native_artifacts = [];
    for (const rel of ['nemo-ane/libnemo_ane.dylib', 'speech-cpp/libspeech.4.dylib']) {
      const path = join(CACHE_ROOT, rel);
      if (existsSync(path)) summary.native_artifacts.push({ path, sha256: await hashFile(path) });
    }
    if (manifest.roles?.asr_primary === 'nemo-baseline' && summary.native_artifacts[0]?.sha256 !== manifest.bundle.native_sha256) {
      throw Error('Native ANE library disagrees with the frozen manifest hash');
    }

    // Resolve and fingerprint the exact selected engine profile before starting
    // inference or playback. A blocked receipt remains screening evidence only.
    const receiptPath = join(outDir, 'model_asset_receipt.json');
    const receiptArgs = ['-m', 'p0.stage8_eval.asset_receipt', '--manifest', join(outDir, 'manifest.json'),
      '--profile', tempTomlPath, '--profile-id', PROFILE_ID, '--output', receiptPath];
    if (process.env.STAGE8_MODEL_FINGERPRINTS) {
      receiptArgs.push('--fingerprints', resolve(process.env.STAGE8_MODEL_FINGERPRINTS),
        '--fingerprint-cache', resolve(process.env.STAGE8_FINGERPRINT_CACHE_ROOT || join(ROOT, '.model-cache')));
    }
    try {
      execFileSync(PYTHON_BIN, receiptArgs, {
        cwd: ROOT,
        env: { ...process.env, PYTHONPATH: `${join(ENGINE_ROOT, 'engine/src')}:${ROOT}:${ENGINE_ROOT}`,
          HF_HOME: CACHE_ROOT, HF_HUB_OFFLINE: '1', PYTHONDONTWRITEBYTECODE: '1' },
        stdio: 'inherit',
      });
      summary.model_asset_receipt_sha256 = await hashFile(receiptPath);
      summary.model_asset_receipt_status = JSON.parse(await readFile(receiptPath, 'utf8')).status;
    } catch (error) {
      summary.model_asset_receipt_status = 'BLOCKED';
      summary.model_asset_receipt_error = String(error.message);
    }

    const tokenFile = join(scratchDir, 'private.token');
    const modelTrace = join(outDir, 'model.jsonl');
    await writeFile(modelTrace, '');
    try {
      await fetch('http://127.0.0.1:18765/v1/health');
      throw Error('Port 18765 already has a service. The harness requires its own instance.');
    } catch (error) {
      if (error.cause?.code !== 'ECONNREFUSED') throw error;
    }

    service = spawn(PYTHON_BIN, ['-m', 'subtitle_service.cli', '--config', tempTomlPath], {
      cwd: ENGINE_ROOT,
      env: {
        ...process.env,
        PYTHONPATH: `${join(ENGINE_ROOT, 'engine/src')}:${ENGINE_ROOT}`,
        HF_HOME: CACHE_ROOT,
        SUBTITLE_TOKEN_FILE: tokenFile,
        SUBTITLE_BENCH_TRACE: modelTrace,
        HF_HUB_OFFLINE: '1',
        PYTHONDONTWRITEBYTECODE: '1',
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    srvLog = createWriteStream(join(outDir, 'server.log'));
    service.stdout.pipe(srvLog, { end: false });
    service.stderr.pipe(srvLog, { end: false });

    await until(async () => {
      if (service.exitCode !== null) throw Error(`Local ASR/MT service exited ${service.exitCode}; see server.log`);
      try {
        const r = await fetch('http://127.0.0.1:18765/v1/health', { signal: AbortSignal.timeout(1000) });
        return r.ok;
      } catch {
        return false;
      }
    }, 60000, 'server ready');

    const token = (await readFile(tokenFile, 'utf8')).trim();
    const optTab = await openTab(`chrome-extension://${extId}/options.html`);
    await until(() => evaluate(optTab, '!!document.querySelector("#token")'), 10000, 'options page');
    const okProfile = await evaluate(optTab, `(async () => {
      await chrome.storage.local.set({ token: ${JSON.stringify(token)}, profile_id: ${JSON.stringify(PROFILE_ID)} });
      const r = await fetch('http://127.0.0.1:18765/v1/profiles', { headers: { Authorization: 'Bearer ' + ${JSON.stringify(token)} } });
      const data = await r.json();
      const prof = data.profiles.find(p => p.id === ${JSON.stringify(PROFILE_ID)});
      return prof?.available === true;
    })()`);
    if (!okProfile) throw Error(`${PROFILE_ID} not available in /v1/profiles`);
  }

  sampler = startProcSampler(service?.pid ?? null, chrome.pid);

  const tab = await openTab(`${baseUrl}/`);
  await cdp('Target.activateTarget', { targetId: tab.targetId });
  await cdp('Page.bringToFront', {}, tab.sessionId);
  await until(() => evaluate(tab, 'document.querySelector("video")?.readyState >= 3'), 20000, 'video ready');
  await installStage8DomProbe(tab);

  if (!SUBTITLES_OFF && extId) {
    const { targetInfo } = await cdp('Target.getTargetInfo', { targetId: tab.targetId });
    extTarget = (await cdp('Target.getTargets', { filter: [{ type: 'tab' }, { exclude: true }] }))
      .targetInfos.find((t) => t.url === targetInfo.url);
    if (!extTarget) throw Error('CDP did not return the video tab target');
    await cdp('Extensions.triggerAction', { id: extId, targetId: extTarget.targetId });
    await until(() => ensureOffscreenRuntimeEnabled(extId), 10000, 'offscreen Network telemetry');
    await until(() => evaluate(tab, '!!document.querySelector("[data-local-video-subtitle]")'), 10000, 'audio capture activation');
  }

  const t0 = Date.now();
  const mediaStartS = await evaluate(tab, 'document.querySelector("video").currentTime');
  const playbackMemory = systemMemory();
  if (playbackMemory.memory_pressure !== 1 || playbackMemory.swap_used_mib === null) {
    throw Error('Memory pressure changed before playback or swap is unavailable');
  }
  if (!sampler.resourceStatus().resource_abort) {
    await evaluate(tab, 'const v=document.querySelector("video"); v.playbackRate=1.0; v.play()', true);
  }
  let lastProgressT = -1;
  let stallTicks = 0;
  let loopTicks = 0;
  const maxWallMs = SOAK_INTERACTIVE_S > 0
    ? (SOAK_INTERACTIVE_S + 45) * 1000
    : (MAX_PLAY_S > 0 ? (MAX_PLAY_S + 30) * 1000 : 52 * 60 * 1000);
  let drain = null;
  let switchCount = 0;
  const interactiveSchedule = SOAK_INTERACTIVE_S <= 0
    ? []
    : (SOAK_INTERACTIVE_S <= 60
      ? [
          { atS: 6, kind: 'pause' },
          { atS: 8, kind: 'resume' },
          { atS: 12, kind: 'seek', targetS: 25 },
          { atS: 16, kind: 'burst_seek', targets: [15, 28, 35, 20, 14] },
          { atS: 22, kind: 'src_switch', targetS: 18 },
        ]
      : [
          // Cycle 0
          { atS: 45, kind: 'pause' },
          { atS: 53, kind: 'resume' },
          { atS: 72, kind: 'seek', targetS: 56 }, // traverses pure BGM 55-82.6s
          { atS: 95, kind: 'burst_seek', targets: [85, 300, 900, 1500, 120] },
          { atS: 122, kind: 'src_switch', targetS: 200 },
          // Cycle 1
          { atS: 165, kind: 'pause' },
          { atS: 173, kind: 'resume' },
          { atS: 195, kind: 'seek', targetS: 900 },
          { atS: 222, kind: 'burst_seek', targets: [920, 1800, 2100, 2400, 600] },
          { atS: 250, kind: 'src_switch', targetS: 1500 },
          // Cycle 2
          { atS: 315, kind: 'pause' },
          { atS: 323, kind: 'resume' },
          { atS: 345, kind: 'seek', targetS: 1800 },
          { atS: 372, kind: 'burst_seek', targets: [1820, 300, 2100, 2500, 14] },
          { atS: 400, kind: 'src_switch', targetS: 2100 },
          // Cycle 3
          { atS: 465, kind: 'pause' },
          { atS: 473, kind: 'resume' },
          { atS: 495, kind: 'seek', targetS: 2400 },
          { atS: 522, kind: 'burst_seek', targets: [2420, 450, 750, 1050, 1350] },
          { atS: 550, kind: 'src_switch', targetS: 300 },
        ].filter((item) => item.atS < SOAK_INTERACTIVE_S - 4));
  let scheduleCursor = 0;

  async function flushClockAnchors() {
    const anchors = await evaluate(tab, 'window.__stage8Anchors ? window.__stage8Anchors.splice(0) : []');
    for (const anchor of anchors) {
      clockAnchorsStream.write(JSON.stringify(anchor) + '\n');
      clockAnchorsCount++;
    }
  }

  async function runInteractiveAction(item, elapsedS) {
    const beforeT = await evaluate(tab, 'Number(document.querySelector("video").currentTime.toFixed(2))');
    let afterT = beforeT;
    let detail = {};
    if (item.kind === 'pause') {
      await evaluate(tab, 'document.querySelector("video").pause()');
      afterT = await evaluate(tab, 'Number(document.querySelector("video").currentTime.toFixed(2))');
    } else if (item.kind === 'resume') {
      await evaluate(tab, 'document.querySelector("video").play()', true);
      afterT = await evaluate(tab, 'Number(document.querySelector("video").currentTime.toFixed(2))');
    } else if (item.kind === 'seek') {
      afterT = await evaluate(tab, `(() => {
        const v = document.querySelector('video');
        const d = Number.isFinite(v.duration) && v.duration > 12 ? v.duration : 10000;
        const tgt = Math.min(${item.targetS}, Math.max(1, d - 10));
        v.currentTime = tgt;
        return Number(v.currentTime.toFixed(2));
      })()`);
      detail = { target_s: item.targetS };
    } else if (item.kind === 'burst_seek') {
      const intervalMs = SOAK_INTERACTIVE_S <= 60 ? 250 : 350;
      const jumps = [];
      for (const tgt of item.targets) {
        const cur = await evaluate(tab, `(() => {
          const v = document.querySelector('video');
          const d = Number.isFinite(v.duration) && v.duration > 12 ? v.duration : 10000;
          v.currentTime = Math.min(${tgt}, Math.max(1, d - 10));
          return Number(v.currentTime.toFixed(2));
        })()`);
        jumps.push(cur);
        await sleep(intervalMs);
      }
      afterT = jumps[jumps.length - 1] ?? beforeT;
      detail = { targets: item.targets, landed: jumps };
    } else if (item.kind === 'src_switch') {
      switchCount++;
      const nextSrc = switchCount % 2 === 1 ? '/media2.mp4' : '/media.mp4';
      afterT = await evaluate(tab, `(async () => {
        const v = document.querySelector('video');
        await new Promise((res) => {
          let done = false;
          const finish = () => { if (!done) { done = true; res(); } };
          v.addEventListener('loadedmetadata', finish, { once: true });
          setTimeout(finish, 5000);
          v.src = ${JSON.stringify(nextSrc)};
          v.load();
        });
        const d = Number.isFinite(v.duration) && v.duration > 12 ? v.duration : 10000;
        v.currentTime = Math.min(${item.targetS}, Math.max(1, d - 10));
        v.playbackRate = 1.0;
        await v.play();
        return Number(v.currentTime.toFixed(2));
      })()`, true);
      detail = { next_src: nextSrc, target_s: item.targetS };
    }
    interactiveEventsStream?.write(JSON.stringify({
      t_ms: Date.now(),
      elapsed_s: +elapsedS.toFixed(2),
      action: item.kind,
      detail,
      media_time_before: beforeT,
      media_time_after: afterT,
    }) + '\n');
    stallTicks = 0;
    lastProgressT = -1;
  }

  while (Date.now() - t0 < maxWallMs) {
    if (sampler.resourceStatus().resource_abort) {
      await evaluate(tab, 'document.querySelector("video").pause()');
      break;
    }
    const elapsedS = (Date.now() - t0) / 1000;
    if (SOAK_INTERACTIVE_S > 0 && elapsedS >= SOAK_INTERACTIVE_S) {
      await evaluate(tab, 'document.querySelector("video").pause()');
      await sleep(1500);
      break;
    }
    while (scheduleCursor < interactiveSchedule.length && elapsedS >= interactiveSchedule[scheduleCursor].atS) {
      await runInteractiveAction(interactiveSchedule[scheduleCursor], (Date.now() - t0) / 1000);
      scheduleCursor++;
    }
    await sleep(1000);
    loopTicks++;
    const st = await evaluate(tab, `(() => {
      const v = document.querySelector('video');
      const q = v.getVideoPlaybackQuality();
      return { ct: v.currentTime, paused: v.paused, seeking: v.seeking, ended: v.ended, tf: q.totalVideoFrames, df: q.droppedVideoFrames };
    })()`);
    playbackTicksStream.write(JSON.stringify({
      t_ms: Date.now(),
      media_time: Number(st.ct.toFixed(3)),
      paused: st.paused,
      seeking: st.seeking,
      ended: st.ended,
      total_frames: st.tf,
      dropped_frames: st.df,
    }) + '\n');
    if (loopTicks % 5 === 0) {
      await flushClockAnchors();
    }
    if (st.ended) {
      if (SOAK_INTERACTIVE_S > 0 && (Date.now() - t0) / 1000 < SOAK_INTERACTIVE_S - 2) {
        await runInteractiveAction({ kind: 'seek', targetS: 14 }, (Date.now() - t0) / 1000);
        await evaluate(tab, 'document.querySelector("video").play()', true);
        continue;
      }
      if (!SUBTITLES_OFF) {
        const drained = await until(() => {
          if (sampler.resourceStatus().resource_abort) return 'resource_abort';
          const hasSocket = [...sockets.values()].some((socket) => socket.sessionId && socket.pcms > 0);
          if (hasSocket && [...sockets.values()].every((socket) => socket.closed)) return 'socket_closed';
          return false;
        }, 12000, 'websocket drain').catch(() => 'drain_timeout');
        drain = drained;
        await sleep(200);
      }
      break;
    }
    if (st.paused || st.seeking) {
      stallTicks = 0;
    } else if (st.ct <= lastProgressT + 0.05) {
      stallTicks++;
      if (stallTicks >= 30) throw Error(`Video playback stalled at ${st.ct}s`);
    } else {
      stallTicks = 0;
      lastProgressT = st.ct;
    }
  }

  const endStats = await evaluate(tab, `(() => {
    const v = document.querySelector('video');
    const q = v.getVideoPlaybackQuality();
    return {
      current_time: Number(v.currentTime.toFixed(2)),
      ended: v.ended,
      duration_actual_s: v.duration,
      page_visible: !document.hidden,
      total_frames: q.totalVideoFrames,
      dropped_frames: q.droppedVideoFrames,
    };
  })()`);
  await flushClockAnchors();
  const { data } = await cdp('Page.captureScreenshot', { format: 'png' }, tab.sessionId);
  await writeFile(join(outDir, 'shot_end.png'), Buffer.from(data, 'base64'));
  const samples = await sampler.stop();
  if (!SUBTITLES_OFF && extId && extTarget) {
    await cdp('Extensions.triggerAction', { id: extId, targetId: extTarget.targetId }).catch(() => {});
    await sleep(1500);
  }

  summary.result = {
    wall_seconds: +((Date.now() - t0) / 1000).toFixed(1),
    media_start_s: mediaStartS,
    playback_starting_memory: playbackMemory,
    ...endStats,
    drop_rate_pct: endStats.total_frames > 0 ? +((endStats.dropped_frames / endStats.total_frames) * 100).toFixed(3) : null,
    diag_counts: diagCounts,
    dom_kind_counts: domKindCounts,
    dom_event_counts: domEventCounts,
    srv_peak_rss_mib: Math.max(0, ...samples.map((s) => s.srv_rss_mib)),
    srv_peak_cpu_pct: Math.max(0, ...samples.map((s) => s.srv_cpu_pct)),
    chrome_peak_rss_mib: Math.max(0, ...samples.map((s) => s.chrome_rss_mib)),
    ...sampler.resourceStatus(),
    lifecycle: SUBTITLES_OFF ? null : summarizeLifecycle(),
    drain_outcome: drain,
    clock_anchors: clockAnchorsCount,
  };
  await writeFile(join(outDir, 'chrome_run_summary.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log('STAGE8_CHROME_DONE', JSON.stringify(summary));
  if (SOAK_INTERACTIVE_S > 0) {
    if (
      summary.result.resource_abort ||
      summary.result.wall_seconds < SOAK_INTERACTIVE_S - 2 ||
      summary.result.lifecycle?.extension_stopped_with_error
    ) {
      process.exitCode = 2;
    }
  } else if (summary.result.resource_abort || !endStats.ended || (MAX_PLAY_S > 0 && endStats.current_time < MAX_PLAY_S - 0.1)) {
    process.exitCode = 2;
  }
} catch (error) {
  await writeFile(join(outDir, 'chrome_run_failure.json'), JSON.stringify({
    ...summary, ...sampler?.resourceStatus(), error: String(error),
  }, null, 2) + '\n');
  throw error;
} finally {
  await sampler?.stop();
  const serviceClosed = service?.exitCode === null ? once(service, 'close') : Promise.resolve();
  if (service?.exitCode === null) service.kill('SIGTERM');
  await cdp('Browser.close', {}, undefined, 2000).catch(() => undefined);
  chrome.kill();
  site.closeAllConnections();
  site.close();
  await Promise.race([serviceClosed, sleep(3000)]);
  const streams = [cdpDiagStream, domEventsStream, clockAnchorsStream, procSamplesStream,
    lifecycleStream, capturedPcmStream, playbackTicksStream, interactiveEventsStream, srvLog].filter(Boolean);
  await Promise.all(streams.map((stream) => { stream.end(); return once(stream, 'finish'); }));
  await rm(scratchDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }).catch(() => {});
}
