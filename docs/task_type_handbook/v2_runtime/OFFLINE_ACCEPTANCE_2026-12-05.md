# V2 离线验收记录（2026-12-05）

仅离线保存材料；未读取或操作远程。原版871个基线文件未改变。所有记录先保存，用户授权仅在离线检查全部通过且无未解决问题后关机。

## 起始识别（原图、真实GPU OCR）

包含初始化、题型/题号、真实Start/A零点及生产点击前核验；下方仅为虚拟发出点击，远程起波延迟未测。

| Prompt | 识别秒 | 点击前核验秒 | 含初始化合计秒 |
|---|---:|---:|---:|
| 16453691 | 6.437 | 0.141 | 6.593 |
| 16453481 | 1.172 | 0.125 | 1.297 |

## 四道原Both Good题复测

原始完整A/B录音真实GPU重新生成一次联合观察，固定A后B；仅标点/措辞修复后统一重算单次文字比较，复用本轮新笔记，不冒充又录了一遍。每题身份、WAV哈希、GPU驻留与源码指纹分别保存。

| Prompt / Run | 旧→新 | 音频子进程秒 | 文字调用秒 | 虚拟表单秒 |
|---|---|---:|---:|---:|
| 16453612 / 34150 | Both Good → A | 43.109 | 6.797 | 4.187 |

- 16453612：A uses a softer, supportive tone, making it more empathetic, while B is more assertive and declarative.
- 回填理由：A's softer, supportive tone makes the opening more empathetic compared to B's assertive phrasing.

| 16453547 / 35387 | Both Good → B | 41.281 | 7.031 | 2.469 |

- 16453547：A uses more hesitant phrasing with self-doubt, making it fragmented, while B is direct and quicker with a structured pace.
- 回填理由：B's more assertive phrasing and faster, structured rhythm fit the story summary better.

| 16453691 / 34150 | Both Good → A | 36.500 | 7.641 | 2.343 |

- 16453691：A uses sharper, more distinct phrasing and pronounced pauses, making the critique feel more pointed compared to B’s smoother, continuous delivery.
- 回填理由：A's sharper phrasing and pronounced pauses make the critique feel more pointed compared to B's smoother, continuous phrasing.

| 16453481 / 34150 | Both Good → Both Good | 40.484 | 7.578 | 2.438 |

- 16453481：A uses sharper pacing and emphatic pauses to emphasize key points like '40 pounds,' making it more directive. B's smoother, narrative tone fits better for explanatory parts, especially when describing characters.
- 回填理由：A's emphatic pauses and sharper pacing work well for setting up the case, while B's smoother rhythm is better suited for explanatory descriptions.

## 当前生产流程

1. GPU读取本题号、已登记说明、唯一Start及A零点；通过后直接起播，完整表单核验延后。
2. 先开录音再点击；按网页真实状态采集A后B，自动接播不重复点击。保存实际覆盖、音频哈希与起止证据；不足部分不编造。
3. GPU一次联合听音观察与实际完整表单定位并行；分析期间沿用同题网页短听，不播放本地录音。
4. 音频子进程退出释放显存；按题号/token关闭本检测器OCR后，Qwen一次固定A后B生成比较、选择和理由，随后卸载并恢复GPU OCR。
5. 结果就绪取消后续短听；保留现有人工文字/不同选择，按已绑定当前字段慢速物理输入。V2不为结果回填额外暂停页面。
6. 输入完成只点一次Submit，必须确认真实新题才算线上完成。有效同题结果不再重听重录；本次仅虚拟提交，没有线上换题验收。

## 选择规则与回归

文字对照测试 6/6：含A/B明确优势、A/B小优势、真实平局方向。对照事实是合成文字，仅验证规则，不代表真实音频准确率。
V2专项69项通过；原有音频完整回归通过（309.30秒）；启动器帮助/导入烟测通过。四张原表单使用生产定位、选项确认、理由保护/输入逻辑和单次Submit，键鼠均为虚拟，不是线上提交。虚拟输入未计入真实慢速打字时间。

## 本轮错误与修复

- 第一题实际选A，因理由使用delivery被词汇检查停止：等义替换为phrasing，不改选择或依据。
- 第三题完整输出A、B、contrast三段标签而非JSON括号：严格接受唯一、完整、原顺序的三段，不补缺段。
- 第三题实际选A，理由中的B’s弯引号被ASCII检查拒绝：转换为等义直引号，不放宽键盘保护。
- 音频子进程失败原先未保留具体原因：先写错误类型、原因、退出码与失败阶段，再向上报告。
- 回放测试器曾将按钮画成内部Response B标签、留白过宽，及按Submit上缘判断命中：已修正虚拟页面与命中测试，生产识别阈值未放宽。

首次失败批次：artifacts/v2_recent_ties_20261205_221201；统一音频复测批次：artifacts/v2_recent_ties_20261205_221541。失败保留，不拿后续结果掩盖首次失败。

## 使用与尚未验证的范围

从本分支 launch_v2.py 启动V2独立版，禁止换回原版入口冒充V2。模型只复用权重/本题有效笔记，不跨题复用答案。改变题号、已有人工内容、暂停/失焦和GPU未驻留继续保护。
当前离线检查通过：True。未进行新题在线首听到提交，未验证远程起波时延；不能保证未来所有页面无新反例。下次使用仍按当前真实页面保护，不把本离线结果当线上通过。

机器报告：artifacts/v2_offline_acceptance_2026-12-05.json；模型结果：artifacts/v2_recent_ties_20261205_221932；全部源码SHA256见机器报告。
