# 本次诊断探针存档

[实验口径与检查结果](README.md) · [审阅主文档](../../live_video_translate_review_2026-12-12.md)

以下是 2026-12-12 使用的临时分析脚本。保留为文字证据，便于检查测量边界和重建探针。它们依赖本机已有缓存、原始证据、当前源码和 macOS 权限，仅适用于这次冻结输入。脚本没有加入服务、自动化或正式门禁。判断某轮是否有效时，必须同时检查进程结束状态、固定分母和守卫，不能只读局部输出。主报告的输入和输出摘要保存在 [summary.json](summary.json)。

## 提取到一次性目录

在仓库根执行。只提取文本，不加载模型。后续命令均以同一 shell 的 `T` 为临时输出目录。已有文件不覆盖。

```sh
T=$(mktemp -d)
python3 - "$T" <<'PY'
from pathlib import Path
import re, sys
src = Path("docs/experiments/stage8-review-2026-12-12/probes.md").read_text()
items = re.findall(r"^### ([a-z0-9_]+\.py)\n\n```python\n(.*?)^```$", src, re.S | re.M)
assert len(items) == len({key for key, _ in items}) == 11
for name, source in items:
    compile(source, name, "exec")
    with (Path(sys.argv[1]) / name).open("x") as out:
        out.write(source)
PY
```

## 执行记录

这些命令分开执行。真实硬件推理依赖 Metal 和 Core ML，可用性受系统压力影响。`guard.py` 仅将现有 [run_round1_guard](../../../p0/stage8_eval/run_round1_guard.py) 子进程入口替换成本次相应模块，沿用同一阈值与信号处理。所有时间与引用基于这次输入和版本。

| 命令 | 作用和结果 |
| --- | --- |
| `PYTHONPATH=.:engine/src engine/.venv/bin/python -B "$T/review.py"` | 复算历史三代，导出本次 `seg.csv`、`unit.csv`。这两个文件对应交付目录的 chrome-segments 和 chrome-units |
| `PYTHONPATH=.:engine/src engine/.venv/bin/python -B "$T/fault.py"` | 本机回环 WS，使用测试夹具与历史首段注入失败。检查输出中的事件次序，进程返回 0 不代表终态正确 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/asr_guard.jsonl" asr asr_probe` | 捕获音频六臂，生成 asr_results.json。完成 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/full_guard.jsonl" asr full_asr` | 全集两臂，生成 full 与 full_metrics。完成 |
| `PYTHONPATH=.:engine/src engine/.venv/bin/python -B "$T/full_compare.py"` | 读取上一步，重算全片串接与抽样区间。主报告取按参考字数加权的 paired scene bootstrap ratio difference |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/mt_guard.jsonl" mt mt_probe` | 多次加载的提示消融。触发压力中止，不能将部分日志视作正式实验 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/single_guard.jsonl" mt mt_single` | 单次加载 13 对，生成 mt_single.jsonl。完成 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/handoff_guard.jsonl" mt handoff` | 读取 asr_results 和 mt_single，按时间顺序连续处理。触发压力中止 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/handoff_capped_guard.jsonl" mt handoff_capped` | 限制 MLX 空闲缓存重试。触发压力中止 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/dev60_guard.jsonl" asr dev60` | 同 Dev60 旧首筛入口，初始压力不满足条件，未启动 |
| `PYTHONPATH=.:engine/src:$T HF_HUB_OFFLINE=1 engine/.venv/bin/python -B "$T/guard.py" --log "$T/dev60_retry_guard.jsonl" asr dev60` | 恢复正常后再次尝试，持续压力中止。未产生可比较的 P95 |

## 原始探针

### guard.py

```python
import sys
from p0.stage8_eval import run_round1_guard as guard
guard.MODULES[sys.argv[3]]=sys.argv[4]
sys.argv.pop(4)
sys.exit(guard.main())
```

### review.py

```python
import json, math, collections, statistics, csv, sys, hashlib
from pathlib import Path
from p0.stage8_eval.score import nearest_rank_quantile as q, lcp_len
p=Path('p0/evidence/stage8-round1-20261201')
def rows(f):return list(map(json.loads,f.open()))
def dist(v):
 return tuple(round(q(v,s),2) for s in (0.5,.95,1))
for suffix in ('','_hymt3','_w8a32_hymt3'):
 base=p/'chrome'/('candidate'+suffix)
 run=json.loads((p/'chrome'/('aggregate_report'+suffix+'.json')).read_text())['roles']['candidate']
 dom=run['structural_dom']
 units={u['unit_id']:u for u in rows(p/'alignment/units_120s.jsonl') if u['eligible']}
 a=rows(base/'model.jsonl')
 c=rows(base/'cdp_diagnostics.jsonl')
 ready=[e for e in c if e.get('type')=='ready']
 assert len(ready)==1
 sid,epoch=ready[0]['session_id'],ready[0]['epoch']
 assert {e['session_id'] for e in a}=={sid}
 assert all((e.get('session_id'),e.get('epoch'))==(sid,epoch) for e in c if 'seq' in e)
 m=collections.defaultdict(dict)
 for r in a:
  if r.get('segment_id') is not None and r['stage']!='ws_delta_sent':
   assert r['stage'] not in m[r['segment_id']]
   m[r['segment_id']][r['stage']]=r
 d=dom['pcm_alignment']
 def src(t):return (d['source_offset_samples']+t*d['source_samples_per_capture_sample'])/16.
 audio=[r for r in a if r['stage']=='pcm_accepted']
 seqs={}
 for segid,e in m.items():
  if 'ws_sent' not in e:
   print('empty segment',segid,e['asr_end']['text_ja']); continue
  ws=e['ws_sent']
  s=ws['seq']
  cd=[t for t in c if t.get('seq')==s]
  evs=[t for t in cd if t['stage'] in ('dom_update','dom_visible')]
  f,=[t for t in evs if t['kind']=='final']
  rec,=[t for t in cd if t.get('type')=='caption']
  assert f['text_zh']==rec['text_zh']==ws['text_zh'] and ws['end_sample']==rec['end_sample']
  def ms(st):return e[st]['t']*1000
  pcm=next(r['t'] for r in audio if r['end_sample']>=ws['end_sample'])*1000
  pp=[x for x in evs if x['kind']=='preview']
  prefix=lcp_len(pp[0]['text_zh'],f['text_zh']) if pp else None
  first=next((x for x in evs if all(y['text_zh'].startswith(f['text_zh'][:2]) for y in evs if y['t']>=x['t'])),None)
  assert first
  r=dict(seq=s,segment=segid,cut=e['vad_released']['cut_reason'],start=src(ws['start_sample']),end=src(ws['end_sample']),wait=ms('vad_released')-pcm,asrQ=ms('asr_start')-ms('vad_released'),asr=ms('asr_end')-ms('asr_start'),mtQ=ms('mt_start')-ms('asr_end'),mt=ms('mt_end')-ms('mt_start'),emit=ms('ws_sent')-ms('mt_end'),ws=ms('ws_sent')-pcm,render=f['t']-rec['t'],preview=bool(pp),lcp=prefix,firstLead=f['perf_now_ms']-evs[0]['perf_now_ms'],prefixLead=f['perf_now_ms']-first['perf_now_ms'],generated=e['mt_end']['gen_tokens'],fed=e['mt_end']['fed_tokens'])
  seqs[s]=r
 assert len(seqs)==run['lifecycle']['ws_finals']
 print(suffix or 'qwen',len(seqs),'DOM',dom['unit_end_to_final_dom_p50_ms'],dom['unit_end_to_final_dom_p95_ms'],'bgm60-70',[(r['seq'],r['start'],r['end']) for r in seqs.values() if 60000<r['end'] and r['start']<70000])
 print('n sources',len(m),'asrNative',dist([e['asr_end']['ane_timings']['total_ms'] for e in m.values()]))
 print('preview',[(s,r['lcp']) for s,r in seqs.items() if r['preview']])
 print('ms', {k:dist([r[k] for r in seqs.values()]) for k in ('ws','wait','asr','mt','render','firstLead','prefixLead')})
 for cut in ('energy_valley','vad_natural','vad_tail'):
  by=[r for r in seqs.values() if r['cut']==cut]
  print(cut,len(by),{k:dist([r[k] for r in by]) for k in ('wait','ws')})
 if suffix!='_w8a32_hymt3':continue
 print('other ms',{k:dist([r[k] for r in seqs.values()]) for k in ('asrQ','mtQ','emit','generated','fed')})
 print('mean', {k:round(statistics.mean([r[k] for r in seqs.values()]),2) for k in ('ws','wait','asr','mt','render','firstLead','prefixLead')})
 print('top segments',[(x['seq'],x['cut'],*[round(x[k]) for k in ('wait','asr','mt','ws','render')]) for x in sorted(seqs.values(),key=lambda x:-x['ws'])[:6]])
 print('tokens',[(s,r['generated'],r['fed'],round(r['mt'])) for s,r in seqs.items()])
 out=[]
 for u in dom['units']:
  unit=units[u['unit_id']]
  matched=[c[line-1] for line in u['matched_dom_event_lines']]
  final=c[u['final_dom_event_line']-1]
  r=seqs[final['seq']]
  delay=u['unit_end_to_final_dom_ms']
  def shift(fn):
   return max(delay+(x['perf_now_ms']-final['perf_now_ms'])-fn(seqs[x['seq']]) for x in matched)
  gap=r['end']-unit['end_sample']/16
  out.append(dict(unit_id=u['unit_id'],matches='|'.join(map(str,[x['seq'] for x in matched])),seq=r['seq'],cut=r['cut'],unit_end_ms=unit['end_sample']/16,seg_end_ms=r['end'],gap_ms=gap,release_wait_ms=r['wait'],asr_ms=r['asr'],mt_ms=r['mt'],seg_to_ws_ms=r['ws'],receipt_to_dom_ms=r['render'],residual_ms=delay-gap-r['ws'],final_dom_ms=delay,clock_uncertainty_ms=u['unit_end_clock_uncertainty_ms'],mt_x1_3_ms=shift(lambda e:e['mt']*(1-1/1.3)),mt_x2_ms=shift(lambda e:e['mt']/2),asr_x2_ms=shift(lambda e:e['asr']/2),both_x2_ms=shift(lambda e:(e['asr']+e['mt'])/2),zero_compute_ms=shift(lambda e:e['asr']+e['mt']),zero_release_wait_ms=shift(lambda e:e['wait']),release_cap_200_ms=shift(lambda e:max(e['wait']-200,0)),fixed_prefix_ms=shift(lambda e:e['prefixLead'])))
 assert len(out)==len(units)==26
 for k in list(out[0])[6:]:
  if k.endswith('_ms'):
   arr=[r[k] for r in out];print(k,dist(arr),'counts > 1200,1500',sum(t>1200 for t in arr),sum(t>1500 for t in arr))
 print('slowest U seq reason gap wait asr mt seg→ws residual total')
 for r in sorted(out,key=lambda x:-x['final_dom_ms'])[:10]:print(r['unit_id'][-2:],r['seq'],r['cut'],*[round(r[t]) for t in ('gap_ms','release_wait_ms','asr_ms','mt_ms','seg_to_ws_ms','residual_ms','final_dom_ms')])
 for k,fn in [('1.3mt',lambda r:r['mt']*(1-1/1.3)),('2mt',lambda r:r['mt']/2),('2asr',lambda r:r['asr']/2),('both',lambda r:(r['asr']+r['mt'])/2),('perfect',lambda r:r['asr']+r['mt']),('no wait',lambda r:r['wait']),('cap wait 200',lambda r:max(r['wait']-200,0))]:print(k,'ws',dist([r['ws']-fn(r) for r in seqs.values()]))
 for name,data in [('unit',out),('seg',list(seqs.values()))]:
  with (Path(__file__).parent/(name+'.csv')).open('w') as f:
   w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');w.writeheader()
   for r in data:w.writerow({k:round(v,3) if isinstance(v,float) else v for k,v in r.items()})
```

### asr_probe.py

```python
from pathlib import Path
import base64, json, hashlib, collections
import sherpa_onnx
from subtitle_service.local_pipeline import _SmartSegmenter, NeMoAneBridge, VAD_SHA, silero_config, _has_meaningful_ja
from p0.stage8_eval.score import score_asr, nearest_rank_quantile
from p0.stage8_eval.run_p1b_vad_2x2 import detect_unprotected_overlaps
base=Path('p0/evidence/stage8-round1-20261201')
arm=base/'chrome/candidate_w8a32_hymt3'
def lines(p):return list(map(json.loads,p.open()))
raw=lines(arm/'captured_pcm.jsonl')
assert len(raw)==1877 and len(set(x['session_id'] for x in raw))==1
frames=[base64.b64decode(x['pcm_b64'],validate=True) for x in raw]
assert all(len(x)==2048 for x in frames[:-1])
print('capture',hashlib.sha256(b''.join(frames)).hexdigest(),flush=True)
report=json.load(open(base/'chrome/aggregate_report_w8a32_hymt3.json'))['roles']['candidate']
mapping=report['structural_dom']['pcm_alignment']
assert abs(mapping['source_samples_per_capture_sample']-1)<1e-7 and abs(mapping['source_offset_samples']+529)<1e-5
units=[x for x in lines(base/'alignment/units_120s.jsonl') if x['eligible']]
assert len(units)==26
ref=''.join(x['reference_ja'] for x in units)
cache=Path('.model-cache')
vad_path=cache/'reazonspeech-assets/silero_vad.onnx'
assert hashlib.sha256(vad_path.read_bytes()).hexdigest()==VAD_SHA
trace=[x for x in lines(arm/'model.jsonl') if x['stage']=='asr_end']
bridge=NeMoAneBridge(cache/'nemo-ane',cache/'speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf')
results=[]
memo={}
try:
 for limit,pause in [(2.8,180),(2.8,140),(2.6,180),(2.4,180),(2.2,180),(2.0,180)]:
  cfg=silero_config(vad_path,pause)
  seg=_SmartSegmenter(sherpa_onnx.VoiceActivityDetector(cfg,buffer_size_in_seconds=120),max_segment_s=limit,overlap_ms=350)
  cues=[]
  for frame in frames+[None]:
   for ch in seg.push(frame):
    st=ch.start_sample
    en=st+len(ch.samples)
    key=(st,en,ch.dedup_before_sample,hashlib.sha256(ch.samples.tobytes()).hexdigest())
    if key not in memo:
     memo[key]=bridge.transcribe(ch.samples,pad_samples=8000,use_beam=2,start_sample=st,dedup_before_sample=ch.dedup_before_sample)
    txt=memo[key]
    cues.append(dict(start_sample=st,end_sample=en,dedup_before_sample=ch.dedup_before_sample,cut_reason=ch.cut_reason,release=seg.total_samples,raw=txt,meaningful=bool(_has_meaningful_ja(txt))))
  if limit==2.8 and pause==180:
   assert len(cues)==len(trace)
   assert all((c['start_sample'],c['end_sample'])==(t['start_sample'],t['end_sample']) for c,t in zip(cues,trace))
   print('baseline native text parity',sum(t['raw_text_ja']==c['raw'] for c,t in zip(cues,trace)),'/',len(trace),flush=True)
  rows=[c for c in cues if (c['start_sample']+c['end_sample'])/2-529<115*16000]
  def metric(parts):
   hyp=''.join(c['raw'] for c in parts)
   return score_asr(ref,hyp)
  valid=[c for c in rows if c['meaningful']]
  tt=[]
  for unit in units:
   s=unit['start_sample'];e=unit['end_sample']
   matches=[]
   for c in valid:
    l=c['start_sample']-529;r=c['end_sample']-529
    if s<=(l+r)/2<e or min(e,r)-max(s,l)>=max(1600,(e-s)*.45):matches.append((c['release']-529-e)/16)
   tt.append(max(matches,default=None))
  result=dict(max_segment_s=limit,pause_ms=pause,windows=len(rows),meaningful=len(valid),overlap_errors=len(detect_unprotected_overlaps(cues)),cuts=dict(collections.Counter(c['cut_reason'] for c in rows)),diagnostic_raw=metric(rows),valid_only=dict(n=len(valid),score=metric(valid)),delivered_asr=dict(denominator=26,score=metric(rows if len(valid)==len(rows) else [c if c['meaningful'] else dict(c,raw='') for c in rows]),structural_n=26-tt.count(None),release_p50_ms=nearest_rank_quantile(tt,.5),release_p95_ms=nearest_rank_quantile(tt,.95)),release_ms=tt,segments=cues)
  print(limit,pause,result['windows'],result['meaningful'],result['overlap_errors'],result['cuts'],result['delivered_asr'],flush=True)
  results.append(result)
  (Path(__file__).parent/'asr_results.json').write_text(json.dumps(results,ensure_ascii=False))
finally:
 bridge.close()
```

### full_asr.py

```python
from pathlib import Path
import hashlib, json, collections, itertools
import sherpa_onnx
from subtitle_service.local_pipeline import _SmartSegmenter, NeMoAneBridge, VAD_SHA, silero_config, _has_meaningful_ja
from p0.stage8_eval.score import score_asr, nearest_rank_quantile, normalize_ja_v2
from p0.stage8_eval.run_p1b_vad_2x2 import detect_unprotected_overlaps, group_contiguous_scenes, assign_segments_to_scenes
cache=Path('.model-cache')
out=Path(__file__).parent
pcmf=cache/'stage8-round1/asr/ep01_dev60.pcm'
reff=Path('p0/evidence/stage8-batch2-20261126/t3_mt/b_corrected_654.json')
vad_path=cache/'reazonspeech-assets/silero_vad.onnx'
assert hashlib.sha256(vad_path.read_bytes()).hexdigest()==VAD_SHA
pcm=pcmf.read_bytes()
assert hashlib.sha256(pcm).hexdigest()=='43aa10787c309bb5328b6dd2924aad7b65f743c16c34e8d6e1f31e4e8f5fc2b1'
units=[dict(cue_idx=r['cue_idx'],start_s=r['start_s'],end_s=r['end_s'],reference_ja=r['jp']) for r in json.load(reff.open())['rows']]
scenes=group_contiguous_scenes(units,gap_s=2.0)
assert len(scenes)==82 and len(units)==len(set(u['cue_idx'] for u in units))==654
assert all(u['reference_ja'] and 0<=u['start_s']<u['end_s']<=len(pcm)/32000 for u in units)
print('references',hashlib.sha256(reff.read_bytes()).hexdigest(),flush=True)
bridge=NeMoAneBridge(cache/'nemo-ane',cache/'speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf')
try:
 for limit in [2.8,2.0]:
  cfg=silero_config(vad_path,180)
  seg=_SmartSegmenter(sherpa_onnx.VoiceActivityDetector(cfg,buffer_size_in_seconds=120),max_segment_s=limit,overlap_ms=350)
  cues=[]
  for packet in itertools.chain((pcm[i:i+2048] for i in range(0,len(pcm),2048)),[None]):
   for ch in seg.push(packet):
    txt=bridge.transcribe(ch.samples,pad_samples=8000,use_beam=2,start_sample=ch.start_sample,dedup_before_sample=ch.dedup_before_sample)
    cues.append(dict(start_sample=ch.start_sample,end_sample=ch.start_sample+len(ch.samples),dedup_before_sample=ch.dedup_before_sample,release=seg.total_samples,cut_reason=ch.cut_reason,raw=txt,meaningful=bool(_has_meaningful_ja(txt))))
    if len(cues)%250==0:print(limit,len(cues),flush=True)
  assert seg.total_samples*2==len(pcm)
  (out/f'full_{limit}.json').write_text(json.dumps(cues,ensure_ascii=False))
  assigned,orphans=assign_segments_to_scenes(cues,scenes)
  assert sum(len(v) for v in assigned.values())+len(orphans)==len(cues)
  delays=[]
  by_scene=[];raw_scores=[]
  for sc in scenes:
   sid=sc['scene_id']
   segs=assigned[sid]
   hyp=''.join(c['raw'] for c in segs if c['meaningful'])
   raw=''.join(c['raw'] for c in segs)
   raw_scores.append(score_asr(sc['reference_ja'],raw))
   sd=score_asr(sc['reference_ja'],hyp)
   by_scene.append(dict(scene=sid,start_s=sc['start_s'],end_s=sc['end_s'],units=len(sc['cues']),segments=len(segs),valid=bool(hyp),S=sd['S'],D=sd['D'],I=sd['I'],N=sd['N']))
  for u in units:
   s=round(u['start_s']*16000);e=round(u['end_s']*16000)
   matched=[]
   for c in cues:
    if not c['meaningful']:continue
    l,r=c['start_sample'],c['end_sample']
    if s<=(l+r)/2<e or min(e,r)-max(s,l)>=max(1600,(e-s)*.45):matched.append((c['release']-e)/16)
   delays.append(max(matched,default=None))
  score={k:sum(r[k] for r in by_scene) for k in 'SDIN'}
  valid={k:sum(r[k] for r in by_scene if r['valid']) for k in 'SDIN'}
  for s in (score,valid):s['cer']=sum(s[k] for k in 'SDI')/s['N']
  orphan_chars=sum(len(normalize_ja_v2(c['raw'])) for c in orphans)
  total=dict(max_segment_s=limit,segments=len(cues),useful_segments=sum(c['meaningful'] for c in cues),overlap_errors=len(detect_unprotected_overlaps(cues)),cuts=dict(collections.Counter(c['cut_reason'] for c in cues)),diagnostic_raw={k:sum(r[k] for r in raw_scores) for k in 'SDIN'},valid_only=dict(scene_n=sum(x['valid'] for x in by_scene),score=valid),delivered_asr=dict(scene_n=len(scenes),score=score,units=len(units),matched_n=len(delays)-delays.count(None),release_p50_ms=nearest_rank_quantile(delays,.5),release_p95_ms=nearest_rank_quantile(delays,.95)),orphans=len(orphans),orphan_chars=orphan_chars,cer_charging_orphans=score['cer']+orphan_chars/score['N'])
  print(total,flush=True)
  (out/f'full_metrics_{limit}.json').write_text(json.dumps(dict(summary=total,scenes=by_scene,release_ms=delays)))
finally:
 bridge.close()
```

### full_compare.py

```python
from pathlib import Path
import json, math, random
from p0.stage8_eval.score import _edit_distance, normalize_ja_v2, nearest_rank_quantile as q
from p0.stage8_eval.aggregate import paired_bootstrap_ci
p=Path(__file__).parent
units=json.load(open('p0/evidence/stage8-batch2-20261126/t3_mt/b_corrected_654.json'))['rows']
ref=normalize_ja_v2(''.join(u['jp'] for u in units))
res=[]
for l in ['2.8','2.0']:
 a=json.load((p/f'full_metrics_{l}.json').open());cues=json.load((p/f'full_{l}.json').open())
 print(l,a['summary'],flush=True)
 ds=a['release_ms'];ok=[x for x in ds if x is not None]
 print('release',len(ok),q(ds,.5),q(ds,.95),'ok only',q(ok,.5),q(ok,.95),'<=1200',sum(t<=1200 for t in ok),'early',sum(t<0 for t in ok),'450ms+',sum(t>=450 for t in ok),flush=True)
 txt=normalize_ja_v2(''.join(c['raw'] for c in cues if c['meaningful']))
 raw=normalize_ja_v2(''.join(c['raw'] for c in cues))
 dist=_edit_distance(ref,txt)
 print('full no orphan exclusion',len(txt),len(ref),dist,dist/len(ref),'raw_equal',raw==txt,flush=True)
 a['summary']['concat']={'hyp_len':len(txt),'N':len(ref),'dist':dist,'cer':dist/len(ref),'raw_equals_meaningful':raw==txt}
 res.append(a)
a,b=res
def errs(r):return r['S']+r['D']+r['I']
delta=[errs(y)-errs(x) for x,y in zip(a['scenes'],b['scenes'])]
print('delta 2.0 vs 2.8 by scene',sum(x>0 for x in delta),sum(x<0 for x in delta),sum(x==0 for x in delta),paired_bootstrap_ci(delta))
rng=random.Random(20261126);changes=[]
for _ in range(2000):
 idx=rng.choices(range(82),k=82)
 changes.append(sum(delta[i] for i in idx)/sum(a['scenes'][i]['N'] for i in idx)*100)
print('paired scene bootstrap ratio difference',q(changes,.025),q(changes,.975))
for lo,hi in [(0,900),(900,1800),(1800,2691)]:
 for arm in res:
  c=[s for s in arm['scenes'] if lo<=s['start_s']<hi]
  print(lo,arm['summary']['max_segment_s'],len(c),sum(errs(r) for r in c),sum(r['N']for r in c),sum(errs(r) for r in c)/sum(r['N']for r in c))
print('lost',sum(x is not None and y is None for x,y in zip(a['release_ms'],b['release_ms'])),'gained',sum(x is None and y is not None for x,y in zip(a['release_ms'],b['release_ms'])))
(p/'paired.json').write_text(json.dumps(res))
```

### mt_single.py

```python
from pathlib import Path
import json
from subtitle_service.local_pipeline import HyMt3Translator
from subtitle_service.app import chinese
from p0.stage8_eval.run_round1_mt import model_identity
p=Path.cwd()/'.model-cache/stage8-round1/Hy-MT3-1.8B-MLX-8bit'
identity=model_identity('hy_mt3',p)
print('weights',identity['files_sha256']['model.safetensors'],flush=True)
cases=[
 ('f1','人生の 30分の１でしかないじゃん｡','人生の 1/30でしかないじゃん｡'),
 ('f2','残りは三分の二だよ。','残りは2/3だよ。'),
 ('f3','全体の4分の1です。','全体の1/4です。'),
 ('f4','予算の5分の2を使った。','予算の2/5を使った。'),
 ('f5','成功率は100分の3だ。','成功率は3/100だ。'),
 ('f6','12分の7です。','7/12です。'),
 ('t1','会議はあと30分で始まる。',None),
 ('t2','麻美、もう52分だけど大丈夫？',None),
 ('t3','あの人は5時2分に来る。',None),
 ('g1','ポケベルだ','参考下面的翻译：ポケベル 翻译成 寻呼机\n待翻译文本：ポケベルだ'),
 ('g2','例えば シャーペン１本買うのにも','参考下面的翻译：シャーペン 翻译成 自动铅笔\n待翻译文本：例えば シャーペン１本買うのにも'),
 ('g3','この湯飲み、誰の？','参考下面的翻译：湯飲み 翻译成 茶杯\n待翻译文本：この湯飲み、誰の？'),
 ('g4','ベルが鳴った。',None)]
tr=HyMt3Translator(p,context_turns=4)
with (Path(__file__).parent/'mt_single.jsonl').open('x',buffering=1) as out:
 for idx,ja,alt in cases:
  for arm,txt in [('current',ja),('input_variant',alt or ja)]:
   session=tr.new_session()
   deltas=[]
   zh=tr.translate(session,txt,on_delta=deltas.append)
   m=tr.last_translate_meta
   assert m['expected_prompt_ids_hash']==m['actual_prompt_ids_hash']
   valid=bool(m['valid'] and m['stop_reason']=='eos' and chinese(zh))
   rec=dict(arm=arm,case=idx,ja=txt,raw=zh,valid=valid,stop=m['stop_reason'],delivered=zh if valid else '',delta_count=len(deltas))
   print(json.dumps(rec,ensure_ascii=False),file=out)
   print(arm,idx,zh,m['stop_reason'],valid,flush=True)
   session.close()
```

### fault.py

```python
import asyncio,socket,threading,base64,json,time,sys,tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import uvicorn,sherpa_onnx,jsonschema
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed
from subtitle_service import app,local_pipeline as lp
from subtitle_service.config import Settings
from engine.tests.test_gateway import Fake,ORIGIN,TOKEN,FIXTURE,SCHEMA
ack=threading.Event()
arm=Path('p0/evidence/stage8-round1-20261201/chrome/candidate_w8a32_hymt3')
frames=[base64.b64decode(json.loads(x)['pcm_b64']) for x in (arm/'captured_pcm.jsonl').read_text().splitlines()[:269]]
first=next(r for r in map(json.loads,(arm/'model.jsonl').open()) if r['stage']=='asr_end')
class Rec:
 def decode(self,samples,*,start_sample,**kw):
  assert start_sample==first['start_sample'] and start_sample+len(samples)==first['end_sample']
  return first['raw_text_ja']
class Fault:
 def translate(self,session,text_ja,*,on_delta,**kw):
  assert text_ja==first['raw_text_ja']
  on_delta('麻美')
  assert ack.wait(3)
  raise RuntimeError('injected failure after receipt')
class Backend(Fake):
 uses_ane_asr=ane_runtime_active=uses_speech_cpp_asr=True
 uses_mlx_asr=uses_gpu_scheduler=False
 profile=SimpleNamespace(asr=SimpleNamespace(max_segment_s=2.8,overlap_ms=350,draft_interval_s=0))
 recognizer=Rec()
 translator=Fault()
 vad_pool,asr_pool,mt_pool=(ThreadPoolExecutor(1) for _ in range(3))
 async def open(self,emit,*,record=None):
  vad=sherpa_onnx.VoiceActivityDetector(lp.silero_config(Path('.model-cache/reazonspeech-assets/silero_vad.onnx'),180),buffer_size_in_seconds=120)
  return lp.LocalSession(self,vad,lp._NoopSession(),emit,record)
 async def aclose(self):
  for p in (self.vad_pool,self.asr_pool,self.mt_pool):p.shutdown()
s=Settings.model_validate(tomllib.loads(Path('engine/config/profiles.example.toml').read_text().replace('chrome-extension://<extension-id>',ORIGIN)))
async def probe(port):
 result=[]
 async with connect(f'ws://127.0.0.1:{port}/v1/captions',origin=ORIGIN,proxy=None) as ws:
  await ws.send(json.dumps(FIXTURE['start']))
  while True:
   try:d=json.loads(await asyncio.wait_for(ws.recv(),5))
   except ConnectionClosed as exc:
    print(result,exc.rcvd.code,flush=True)
    return
   jsonschema.validate(d,SCHEMA)
   result.append((d['type'],d.get('seq'),d.get('code')))
   if d['type']=='ready':
    for frame in frames:await ws.send(frame)
   if d['type']=='caption_delta':ack.set()
with socket.socket() as sk:
 sk.bind(('127.0.0.1',0))
 s.server.port=sk.getsockname()[1]
 srv=uvicorn.Server(uvicorn.Config(app.create_app(s,TOKEN,{'reazon-hy':Backend()}),log_level='error',ws='websockets-sansio'))
 thread=threading.Thread(target=srv.run,kwargs={'sockets':[sk]},daemon=True)
 thread.start()
 try:
  deadline=time.monotonic()+5
  while not srv.started:
   assert time.monotonic()<deadline
   time.sleep(.01)
  asyncio.run(probe(s.server.port))
 finally:
  srv.should_exit=True
  thread.join(4)
```

### mt_probe.py

```python
from pathlib import Path
import json, sys, gc
from subtitle_service.local_pipeline import HyMt3Translator
from subtitle_service.app import chinese
from p0.stage8_eval.run_round1_mt import model_identity
p=Path.cwd()/'.model-cache/stage8-round1/Hy-MT3-1.8B-MLX-8bit'
identity=model_identity('hy_mt3',p)
print('weights',identity['files_sha256']['model.safetensors'],flush=True)
cases=[
 ('f1','人生の 30分の１でしかないじゃん｡'),
 ('f2','残りは三分の二だよ。'),
 ('f3','全体の4分の1です。'),
 ('f4','予算の5分の2を使った。'),
 ('f5','成功率は100分の3だ。'),
 ('f6','12分の7です。'),
 ('t1','会議はあと30分で始まる。'),
 ('t2','麻美、もう52分だけど大丈夫？'),
 ('t3','あの人は5時2分に来る。'),
 ('g1','ポケベルだ'),
 ('g2','例えば シャーペン１本買うのにも'),
 ('g3','この湯飲み、誰の？'),
 ('g4','ベルが鳴った。'),
 ('n1','たまには顔見せてあげな。'),
 ('n2','いいなぁ 運んでもらえて｡'),
 ('n3','今は行かないわけじゃない。')]
a=HyMt3Translator.SYSTEM_PROMPT
b=a.replace('Y分之X','X分之Y')
c=a.replace('「X分のY」译为「Y分之X」','30分の1是三十分之一，3分の2是三分之二')
d=c+'\n用词：ポケベル译为寻呼机，シャーペン译为自动铅笔，湯飲み译为茶杯。'
assert len({a,b,c,d})==4
out=[]
for arm,prompt in zip('ABCD',[a,b,c,d]):
 class Probe(HyMt3Translator):
  SYSTEM_PROMPT=prompt
 tr=Probe(p,context_turns=4)
 for idx,ja in cases:
  session=tr.new_session()
  deltas=[]
  zh=tr.translate(session,ja,on_delta=deltas.append)
  m=tr.last_translate_meta
  assert m['expected_prompt_ids_hash']==m['actual_prompt_ids_hash']
  valid=bool(m['valid'] and m['stop_reason']=='eos' and chinese(zh))
  out.append(dict(arm=arm,case=idx,ja=ja,raw=zh,valid=valid,stop=m['stop_reason'],delivered=zh if valid else '',delta_count=len(deltas)))
  print(arm,idx,zh,m['stop_reason'],valid,flush=True)
  session.close()
 del tr
 gc.collect()
(Path(__file__).parent/'mt.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
```

### handoff.py

```python
from pathlib import Path
import json
from subtitle_service.local_pipeline import HyMt3Translator
from subtitle_service.app import chinese
from p0.stage8_eval.run_round1_mt import model_identity
from p0.stage8_eval.score import nearest_rank_quantile as q
p=Path('.model-cache/stage8-round1/Hy-MT3-1.8B-MLX-8bit')
print('weights',model_identity('hy_mt3',p)['files_sha256']['model.safetensors'],flush=True)
t=Path(__file__).parent
tr=HyMt3Translator(p,context_turns=4)
def mt(s,ja,st=None,en=None):
 ds=[]
 zh=tr.translate(s,ja,start_sample=st,end_sample=en,on_delta=ds.append)
 m=tr.last_translate_meta
 assert m['expected_prompt_ids_hash']==m['actual_prompt_ids_hash']
 valid=bool(m['valid'] and m['stop_reason']=='eos' and chinese(zh))
 return dict(input=ja,raw=zh,valid=valid,stop=m['stop_reason'],delivered=zh if valid else '',feed=m['fed_tokens'],gen=m['gen_tokens'],deltas=len(ds))
anchors=[('30分の１','三十分之一'),('三分の二','三分之二'),('4分の1','四分之一'),('5分の2','五分之二'),('100分の3','百分之三'),('12分の7','十二分之七')]
pairs=[r for r in map(json.loads,(t/'mt_single.jsonl').open()) if r['arm']=='current' and r['case'].startswith('f')]
assert len(pairs)==6
with (t/'anchors.jsonl').open('x',buffering=1) as out:
 for r,(surface,target) in zip(pairs,anchors):
  s=tr.new_session()
  assert surface in r['ja']
  txt='参考下面的翻译：'+surface+' 翻译成 '+target+'\n待翻译文本：'+r['ja']
  a=mt(s,txt)
  print(json.dumps(a,ensure_ascii=False),file=out)
  print('anchor',r['case'],a['delivered'],a['valid'],flush=True)
  s.close()
baseline=[r for r in map(json.loads,Path('p0/evidence/stage8-round1-20261201/chrome/candidate_w8a32_hymt3/model.jsonl').open()) if r['stage']=='mt_end']
for run in json.load((t/'asr_results.json').open()):
 l=run['max_segment_s']
 if l not in (2.8,2.0) or run['pause_ms']!=180:continue
 s=tr.new_session()
 with (t/f'chain_{l}.jsonl').open('x',buffering=1) as out:
  rows=[]
  for i,r in enumerate(run['segments'],1):
   if not r['meaningful']:continue
   a=mt(s,r['raw'],r['start_sample'],r['end_sample'])
   rows.append(dict(segment_id=i,start_sample=r['start_sample'],end_sample=r['end_sample'],**a))
   print(json.dumps(rows[-1],ensure_ascii=False),file=out)
  s.close()
  if l==2.8:
   assert len(rows)==len(baseline) and all(x['input']==y['text_ja'] for x,y in zip(rows,baseline))
   print('recorded vs replay text match',sum(x['raw']==y['text_zh'] for x,y in zip(rows,baseline)),len(rows),flush=True)
  print(l,len(rows),sum(r['valid'] for r in rows),sum(r['feed'] for r in rows),sum(r['gen'] for r in rows),sum(r['deltas'] for r in rows),flush=True)
```

### handoff_capped.py

```python
from pathlib import Path
import json
from subtitle_service.local_pipeline import HyMt3Translator
from subtitle_service.app import chinese
from p0.stage8_eval.run_round1_mt import model_identity
from p0.stage8_eval.score import nearest_rank_quantile as q
p=Path('.model-cache/stage8-round1/Hy-MT3-1.8B-MLX-8bit')
print('weights',model_identity('hy_mt3',p)['files_sha256']['model.safetensors'],flush=True)
t=Path(__file__).parent
import mlx.core as mx
mx.set_cache_limit(64*1024*1024)
tr=HyMt3Translator(p,context_turns=4)
def mt(s,ja,st=None,en=None):
 ds=[]
 zh=tr.translate(s,ja,start_sample=st,end_sample=en,on_delta=ds.append)
 m=tr.last_translate_meta
 assert m['expected_prompt_ids_hash']==m['actual_prompt_ids_hash']
 valid=bool(m['valid'] and m['stop_reason']=='eos' and chinese(zh))
 return dict(input=ja,raw=zh,valid=valid,stop=m['stop_reason'],delivered=zh if valid else '',feed=m['fed_tokens'],gen=m['gen_tokens'],deltas=len(ds))
anchors=[('30分の１','三十分之一'),('三分の二','三分之二'),('4分の1','四分之一'),('5分の2','五分之二'),('100分の3','百分之三'),('12分の7','十二分之七')]
pairs=[r for r in map(json.loads,(t/'mt_single.jsonl').open()) if r['arm']=='current' and r['case'].startswith('f')]
assert len(pairs)==6
with (t/'anchors_capped.jsonl').open('x',buffering=1) as out:
 for r,(surface,target) in zip(pairs,anchors):
  s=tr.new_session()
  assert surface in r['ja']
  txt='参考下面的翻译：'+surface+' 翻译成 '+target+'\n待翻译文本：'+r['ja']
  a=mt(s,txt)
  print(json.dumps(a,ensure_ascii=False),file=out)
  print('anchor',r['case'],a['delivered'],a['valid'],flush=True)
  s.close()
baseline=[r for r in map(json.loads,Path('p0/evidence/stage8-round1-20261201/chrome/candidate_w8a32_hymt3/model.jsonl').open()) if r['stage']=='mt_end']
for run in json.load((t/'asr_results.json').open()):
 l=run['max_segment_s']
 if l not in (2.8,2.0) or run['pause_ms']!=180:continue
 s=tr.new_session()
 with (t/f'chain_capped_{l}.jsonl').open('x',buffering=1) as out:
  rows=[]
  for i,r in enumerate(run['segments'],1):
   if not r['meaningful']:continue
   a=mt(s,r['raw'],r['start_sample'],r['end_sample'])
   rows.append(dict(segment_id=i,start_sample=r['start_sample'],end_sample=r['end_sample'],**a))
   print(json.dumps(rows[-1],ensure_ascii=False),file=out)
  s.close()
  if l==2.8:
   assert len(rows)==len(baseline) and all(x['input']==y['text_ja'] for x,y in zip(rows,baseline))
   print('recorded vs replay text match',sum(x['raw']==y['text_zh'] for x,y in zip(rows,baseline)),len(rows),flush=True)
  print(l,len(rows),sum(r['valid'] for r in rows),sum(r['feed'] for r in rows),sum(r['gen'] for r in rows),sum(r['deltas'] for r in rows),flush=True)

print('peak memory MiB',round(mx.get_peak_memory()/2**20,1))
```

### dev60.py

```python
from pathlib import Path
import json
import math
import numpy as np
from p0.stage8_eval.contracts import sha256_file
from p0.stage8_eval.model_adapters import NeMoAneASRAdapter
from p0.stage8_eval.run_round1_nemotron import run_asr_units, _summarize_layers

out = Path(__file__).resolve().parent
cache = Path(".model-cache")
audio = cache / "stage8-round1/asr/ep01_dev60.pcm"
spans = Path("p0/evidence/stage8-batch2-20261126/ep01_dev60_units.jsonl")
old = Path("p0/evidence/stage8-round1-20261201/asr/reazon_ane.json")
assert sha256_file(audio) == "43aa10787c309bb5328b6dd2924aad7b65f743c16c34e8d6e1f31e4e8f5fc2b1"
pcm = np.fromfile(audio, dtype="<i2").astype(np.float32) / 32768
units = [json.loads(line) for line in spans.read_text().splitlines() if line]
ref = json.loads(old.read_text())["rows"]
assert len(ref) == len(units) == len({u["unit_id"] for u in units}) == 60
for u, prev in zip(units, ref, strict=True):
    assert u["eligible"] and u["reference_ja"] and 0 <= u["start_sample"] < u["end_sample"] <= len(pcm)
    assert (u["unit_id"], u["reference_ja"], u["start_sample"], u["end_sample"]) == (
        prev["unit_id"], prev["reference_ja"], prev["input_start"], prev["input_end"])
store = {"input_sha256": {str(p): sha256_file(p) for p in [audio, spans, old]},
         "historical": _summarize_layers(ref), "replays": []}
adapter = NeMoAneASRAdapter(cache / "nemo-ane", cache / "speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf")
try:
    for i in range(3):
        rows = run_asr_units(adapter, pcm, units)["rows"]
        assert len(rows) == 60
        assert all(math.isfinite(r["timing"]["total_ms"]) and r["timing"]["total_ms"] > 0 for r in rows)
        rollup = _summarize_layers(rows)
        stats = []
        for row, prev in zip(rows, ref, strict=True):
            assert row["unit_id"] == prev["unit_id"]
            stats.append(dict(unit_id=row["unit_id"], category=row["category"],
                              matches_previous=row["hyp_ja"] == prev["hyp_ja"],
                              previous_ms=prev["timing"]["total_ms"], timing=row["timing"],
                              flags=row["flags"], **{k: row[k] for k in "SDIN"}))
        matched = sum(r["matches_previous"] for r in stats)
        print(i + 1, matched, rollup["delivered"], flush=True)
        store["replays"].append(dict(index=i + 1, matches_previous_n=matched, layers=rollup, rows=stats))
finally:
    adapter.close()
(out / "dev60.json").write_text(json.dumps(store, ensure_ascii=False, allow_nan=False) + "\n")
```
