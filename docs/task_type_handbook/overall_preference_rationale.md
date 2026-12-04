# 整体偏好理由题：截图与流程卡

01  题型截图与流程手册

整体偏好理由题 · 首份登记 · 2026-12-04

用途：把真实页面、识别条件、模型分工和恢复边界放在一起。以后每种题型按相同格式登记；本版仅完整收录这一种题型，不代表全部题型已完成审计。

![page.png](../../assets/task_type_snapshots/overall_preference_rationale/page.png)

图 1  用户提供的原始页面截图。Prompt #18691647 / Run #34859。


这张图证明什么 | 这张图不能证明什么
页面是无参考对话 A/B；实际表单只有 Overall Preference 与 Rationale。 | 不能证明助手录到了声音，也不能证明模型已分析完成。
A 显示 1:04/1:04，B 显示 0:59/0:59，均标有 Heard in full。 | 网页完成播放不等于本机系统输出录音有效。
题型固定名称：单项整体偏好＋理由题。 | 相同标题或 Play/Pause 状态不能单独决定题型。

范围：仅使用保存截图、日志和源码。未读取当前网页、未启动 OCR 或音频模型；本手册是文档交付，不是修复通过或在线执行成功报告。

02  识别卡：看到什么才确认

![header_players_detail.png](../../assets/task_type_snapshots/overall_preference_rationale/header_players_detail.png)

图 2  页首说明与 A/B 播放器局部放大；完整题号见图 1。

![form_detail.png](../../assets/task_type_snapshots/overall_preference_rationale/form_detail.png)

图 3  实际完整表单：四个偏好选项，理由至少 50 字符。

确认顺序

① 绑定 Prompt＋Run 和本题像素。② 根据实际说明初判无参考对话。③ 网页完整听录 A→B。④ 录音与起止证据通过后，核验实际只有 overall＋rationale，才确认生产分支。

重要提醒：题号识别、播放器识别、完整表单核验、有效录音和模型结果是五种独立状态。首听前的题型初判不能冒充最终字段确认。

03  执行卡：从识别到回填


阶段 | 内部行为与通过条件
01 绑定本题 | 读取完整题号与实际说明；缓存局部像素、控件布局。内容或题号变化时重新核验。
02 环境检查 | 核验 CUDA 音频环境；就绪仅表示环境可用，不表示模型已完成推理。
03 完整录 A | 本题 64 秒。网页播放，本机系统输出回环录音；核验起点、连续进度及终点。
04 验证 A | 文件必须已保存、有非零信号，长度与完整播放证据一致。失败即离开当前流程，不进入 B。
05 完整录 B | 本题 59 秒；采用同样的完整性检查。不能凭网页 Heard in full 跳过录音。
06 核验表单 | 实际字段绑定本题；缺字段或出现独立维度时按实际题型处理。
07 后台分析 | 断句线索→完整音频分段笔记→文字正反比较→理由。网页 A/B 短听与分析并行。
08 结果衔接 | 结果就绪取消后续短听；确认网页暂停；校验题号、音频哈希、证据与版本。
09 回填与提交 | 选择整体偏好；保护已有文字，慢速逐字输入并最终读回。提交服从当次授权。

恢复分支

有效同题录音、笔记与结果通过核验时可恢复；静音或不完整录音不能复用。当前外层恢复仍会新建流程对象并重新进入题号核验，因此用户会看到入口状态再次出现。

结果后的额外导航：当前代码仍有题号验证与向下滚动定位评分区，优先缓存复用，失败时可能追加识别。本题尚未到达该路径。

04  模型卡与时间卡


组件 | 设备 / 输入 | 职责
RapidOCR＋图像处理 | CPU，OCR 最多 4 线程 | 题号、标签、计时文字；像素、按钮图标、波形几何识别。未启用 GPU OCR。
AnyAudio-Judge 7B | GPU / 完整 A、B | 先检查断句与短语中断线索；不能替代整体偏好。可复用绑定有效的同题证据。
Gemma-4 E2B | GPU / 全音频分段 | 默认每段最多 27 秒；覆盖全部音频，交替处理 A/B 片段，生成具体听感笔记。
Qwen2.5 14B | 本机文字推理路径 / 笔记 | 不直接听录音；文字正反比较、必要证据复核、选择与简短理由。实际 GPU 驻留须以运行证据为准。
Gemma-4 E4B | 明确启用的离线诊断 | 这类已登记题型默认不自动追加 E4B 或完整音频 AB/BA 比较。


时间设置 | 实际含义
完整播放 | A 64 秒＋B 59 秒，另加定位、保存等耗时；不含模型分析。
播放观察 | 循环等待约 0.35 秒，另加识别耗时；15 秒无进展报错；播放期限为该段时长＋25 秒。
起播核验 | 最多 12 次，每次间隔 0.2 秒，另加识别耗时；重新定位后最多另试两次。
分析期间短听 | 每段 3–7 秒；段间 0.4–1.2 秒；首轮从起点，后续可随机；只通过网页播放。
模型时间上限 | 总分析进程上限 900 秒；主要 Qwen 文字请求 70 秒。均为超时限额，不是固定停顿。
恢复与人工操作 | 错误恢复等待 2、4、6…秒，封顶 15 秒；人工鼠标停稳 1.2 秒后再核验。
理由输入 | 物理按键慢速输入，有词间及标点停顿；总耗时依文本和输入计划变化，不固定。

05  故障卡：为什么又回第一题

![failure.png](../../assets/task_type_snapshots/overall_preference_rationale/failure.png)

图 4  用户提供的失败界面。81 秒是界面显示的本次尝试耗时，不是模型推理耗时。


时间（日志 UTC） | 本题实际经历
21:42:43 → 21:43:59 | 核对题号，开始录 A，录音全静音失败。
21:44:01 → 21:45:13 | 新建恢复流程，再核对题号、再录 A，仍全静音。
21:45:17 → 21:46:21 | 再次恢复，此次因窗口遮挡中断。遮挡不是前两次静音失败的起因。
21:46:27 → 21:47:48 | 再核对题号、录 A；全静音达到同类错误 3 次上限，停止。

已核验结论

最后一次 whole.wav 保存成功，72.2 秒、16 位双声道，PCM 全为 0；设备为“扬声器 (3- iKF V12 USB)”。没有有效 A，也未进入 B 和模型推理。远端声音传输、静音或输出路由哪一项造成无信号，现有材料不能确定。

界面误解来自两个实现：① 每次恢复新建 ConversationAuto 并重新 run()；② 每次发送 conversation_reset，题数等于起始数＋已完成数。本题未完成，计数一直为第 1 题。

现状：同类错误 3 次或总失败 5 次停止。全静音当前被当作普通可恢复错误，导致重复等待整段 A。建议：及早检测无信号、保留阶段、分开显示识别/录音/模型状态。这些建议尚未实施。

06  保存位置与后续登记规范

以后每种题型保存一张“截图＋流程卡”

一型一档：固定名称与代码 profile；原始页首截图和完整表单截图；示例 Prompt/Run；识别条件及易混题型；录音顺序与模型分工；等待/重试/停止条件；实际案例和验证范围。新题复用流程，不能复用别题答案或听感。

本次文件

可读文档：docs/task_type_handbook/overall_preference_rationale.md
总索引：docs/task_type_handbook/README.md
原始截图与局部图：assets/task_type_snapshots/overall_preference_rationale/
机器登记：assets/task_type_snapshots/overall_preference_rationale.json
本手册：output/pdf/task_type_handbook.pdf

证据与版本

流程依据：conversation_auto.py、isolated_ocr.py、conversation_listening.py、conversation_replay.py、conversation_pipeline.py、direct_delivery_notes.py、gemma_audio_probe.py、overall_delivery_review.py、paired_preference_check.py、conversation_rationale.py、human_mouse.py。

案例目录：artifacts/conversation_auto/20261204_214243_832667、20261204_214401_186866、20261204_214517_765574、20261204_214627_308425。重点材料：events.jsonl、continuous_recovery.json、capture_A/capture_status.json、capture_A/whole.wav。

conversation_auto.py
SHA256 827845ec928bac418aa517c59fcdf1f44e816e71910daf913e5953fe36ac4189

isolated_ocr.py
SHA256 7f243600876bfc0ad38094fc2f502d835d7babfa7160f44b402fc48f97b65414

audio_lab/direct_delivery_notes.py
SHA256 884ff26957be2dcbfc75ff53b105a589d71dc0a481cac121ff7c307669f7a8d2

audio_lab/overall_delivery_review.py
SHA256 6df8f87671a97631f4e14530793b7fe2aa131a90995f97942057bf22ebb1ef07

版本界限：2026-12-04 工作区源码快照；包含既有未提交修改。当前源码流程说明与历史实际执行分开记录。文档更新不改变运行行为，也不代表已完成音频回归或在线验证。
