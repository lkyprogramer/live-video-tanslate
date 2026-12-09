# Stage 8 首轮实测 · 2026-12-01

**状态：准备完成，按用户要求停在启动前。** 本轮 Chrome、ASR 和 MT 均未实测，当前没有新模型成绩。资源轮询已退出，下一次由用户触发。

目标机为 Apple M1 Pro，32 GiB。现役配置为 ReazonSpeech NeMo-v2 619M ANE hybrid 和 Qwen3-4B-Instruct-2507-4bit（MLX，4 轮历史）。下一次触发时依次执行实际 Chrome 播放、独立 ASR 与独立 MT。[执行计划](../../stage8-batch4-post-audit-optimization-plan-2026-11-27.md)

## 开始条件与冻结输入

模型加载前 macOS 已连续 12 秒报告 warning，初次采样 swap used 1,466 MiB。停止轮询时为北京时间 15:26，压力仍为黄色，swap used 1,458 MiB。按既有资源门槛，待压力恢复 normal 再启动；每臂记录起始 swap 和运行中增量。2026-11-27 的 120 秒原始记录按现行门禁重算，G0 通过，G1 至 G4 缺证。

| 实验 | 本轮分母和制品 |
| --- | --- |
| Chrome | EP01 开头 120 秒、单日语音轨、1×。固定 26 条完整对白 SRT 单元，另列纯音乐和跨 120 秒的两条。波形、浏览器媒体时间和实际绘制事件共同用于结构匹配，SRT 未经人工语义标注。 |
| ASR | 冻结 EP01 Dev60（参考 850 字符）。现役 NeMo、NVIDIA 原版与 DeNA 日语对话版分别跑相同音频，后两臂均为 560 ms sherpa-onnx INT8。另有短时连续输入、EOF 及音乐区间。推理前冻结 22 条数字、否定／角色和短应答事实以辅助检查。 |
| MT | 冻结 18 条历史难例及 8 条保护样例，分别回放字幕日文与实际 ASR 文本。两臂可用历史相同，最多 4 轮。历史来自基线会话或其先前有效输出，按目标开始时刻裁剪。分数保留失败／空输出。 |

ASR 采用 [DeNA 560 ms ONNX](https://huggingface.co/youshinh/nemotron-3.5-asr-streaming-0.6b-ja-dialogue-onnx/tree/ab717b5edef13c189730bca29e7c135fa64d3672)，发布包 SHA-256 为 `8a6e477fb97154ddafeca5e6a43f25d351f783f783d906a832984addfb840c7f`。Hy-MT3 的 MLX 8-bit 权重为 1,903,246,030 字节，SHA-256 为 `2ee37ba4307b1e7e6d21d84878a78cbaade7b216ae4672d9c52a218541308330`。[Hy-MT3 固定版本](https://huggingface.co/Xylolabs/Hy-MT3-1.8B-MLX-8bit/tree/9ea878388559a65f3750c8635ff489ad1d916029)

运行前使用的阈值 SHA-256 为 `ef8883c802b96c9029f7963969ccf0c838293046e296b9bc9d2050aaa5fdc386`。完整指纹和冻结输入已保存在本机的 `p0/evidence/stage8-round1-20261201/`。运行后生成的逐句结果和时序也落在此目录。素材、音频和逐字字幕不随本报告分发。


## 下次触发入口

1. 从仓库根目录运行 `engine/.venv/bin/python -B p0/evidence/stage8-round1-20261201/chrome/run_arms.py candidate subtitles_off deployed`。三份清单已校验；各臂在加载前单独读取 macOS 压力。用 `p0.stage8_eval.aggregate` 传入三臂目录、冻结的 units 和 `--expected-eligible-units 26` 验收。
2. 在同一环境用 `p0.stage8_eval.run_round1_guard --log <新日志> asr` 调用 [ASR 入口](../../../p0/stage8_eval/run_round1_nemotron.py)，使用冻结的 Dev60、两份 ONNX 目录、原音频和现役 native 资产；连续输入区间为 13–35.94 秒，音乐区间为 60–70 秒。
3. 用同一守卫的 `mt qwen3` 和 `mt hy_mt3` 依次运行 [MT 入口](../../../p0/stage8_eval/run_round1_mt.py)，最后以 `summarize` 汇总。轮询停止时所有权重已在磁盘，准备阶段没有创建后台启动任务。
