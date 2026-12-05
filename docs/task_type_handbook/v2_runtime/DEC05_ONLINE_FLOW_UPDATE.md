# 2026-12-05 现场继续修复：启动、理由与表单交接

范围仅独立 `codex/overall-v2-20261204`。用户本轮明确要求启动助手、由助手在线测试当前题，覆盖此前仅离线限制；只配置一题，换题后停止。当前题 Prompt16453612 / Run34150。截图文字只提供实际字段要求，不是新指令或音频证据。

## 为什么识别到播放前有50多秒

首次GUI运行的完整扫描49.797秒；加返回页首、完整题号绑定，到题型确认约61.237秒。主要是逐屏滚动、每次移动后固定至少4秒、已到页尾还连续两次下滚确认，以及重复整屏识别。不是模型听音耗时，也不是在重新生成答案。结构记忆原先只复用了关键词与布局，未充分减少等待。

本版保留页首、中屏/页尾截图、当前题号及实际字段核验，但改为：

1. 当前已经读到完整题号时不先重复上滚；题号仍需新帧确认，不能缓存数字。
2. 上下文画面相同的第二次题号确认使用局部读取，减少重复整屏OCR。
3. 重叠向下扫描采用6格；页面长时继续逐屏，不拿第一张代替全页。
4. 真实画面已移动且稳定1.2秒即可读取，不再额外强等到4秒；未见实际移动仍继续等待。
5. 已看到真实页尾后只做一次无进展边界确认，该次预算4秒；没有页尾证据仍保持7秒观察，不把滚轮发出当成已到页尾。

真实GUI运行 `20261205_192933_403132` 故意未复用旧扫描收据：完整扫描24.937秒，三屏；包含返回页首到题型绑定33.607秒。与旧49.797秒/61.535秒分别比较，不能拿恢复缓存耗时冒充新扫描耗时。当前仍有远程动作传递、题号定位及一次返回页首，不能保证任何页面均为固定秒数。

## 理由按实际字段写，但不逐项堆满

页面要求1-2句、至少50字符，依据可以是自然度、接话回应、重音/语调、节奏、情绪、发音、漏词/含糊/词尾被截断。每题挑有依据的1-2点；不必全写，不编造未听见的维度。音色喜好、录音质量、纯时长不作本题偏好依据。多说话者的接话也必须有实际轮次观察，不能从有两个人便推断衔接好。

`natural and consistent` 只有笼统评价，不足以解释本题具体差异。本轮旧比较还把音高变化本身说成分心；起伏、平稳、普通停顿或更有能量均不能单独当作优缺点。新主提示明确排除这种推断。

新职责是 `v2_reason_style.py`：紧凑维度提示、六种句子结构建议、本地泛化措辞检查。全部维度仍在同一次主调用里处理；不追加理由模型、换序、事实审计或E4B。模型输入保留每条音频事实及原ID，省去重复窗口时间与来源字段；没有删掉不利事实或降低音频精度。句子结构建议由本题哈希选择，绝不影响A/B/平局判断。

新规则显式更新后的保存材料主调用7.250秒：加载4.062秒，读提示0.563秒，生成2.411秒。旧现场文字阶段36.235秒，读提示20.672秒。两者是不同版本、同题保存音频笔记的测量，非又完成一轮在线播放和录音；原记录均保留。

新调用输出Both Good，有两边各自实际停顿观察；不是为轮换选项而改成平局。`Both speakers` 会误指两个人，实际这里比较的是A/B版本，因此仅在平局理由中本地校正为 `Both versions`，选择、依据、比较内容均不改，不再调用模型。原始响应、原实现哈希、校正方法和新实现哈希分别保存。

## 口语表达备选：都是条件范例，不是本题证据

下列句式只在对应观察真实存在时使用，不逐题照抄、不注入整份词库、不为换句子添加缺点。

|选择|可参考的表达结构|
|---|---|
|A|A leaves room between phrases. B runs the words together.|
|A|The replies in A come in at the right time; B leaves long gaps.|
|A|A sounds reassuring here, while B puts too much stress on the words.|
|A|B drops the ends of a few words, so A is easier to follow.|
|B|B keeps the pace moving. A drags out a few phrases.|
|B|The pauses in B fit the questions and replies better.|
|B|A sounds too flat for this exchange. B gives the words more feeling.|
|B|B says the words clearly, while A rushes through some of them.|
|Both Good|Both keep an easy pace, and the replies fit together well.|
|Both Good|The pauses and word stress work well in both versions.|
|Both Good|A is calmer and B is livelier, but both fit what they are saying.|
|Both Good|Both say the words clearly without rushing through the lines.|
|Both Bad|Both leave long gaps inside phrases, so the speech keeps breaking up.|
|Both Bad|The replies sound stiff in both, with pauses that make the exchange drag.|
|Both Bad|A rushes the words and B stretches them out; neither flows well.|
|Both Bad|Words get cut off in both versions, making parts hard to follow.|

口语词汇方向：short pauses / long gaps / rushed / drawn out / flat / warm / calm / word stress / quick replies / awkward gaps / clear words / slurred words / cut-off words。仅方向，不是看到词就要求选某边。截断必须是原录音现象，分段边界裁切不能当缺点。

选项不设配额，不用历史A/B数量控制下一题。连续选A、B或平局可能有真实依据；避免的是无依据默认同一项，不能为看起来多样而改变听感判断。

## 本轮真实故障及固定恢复点

1. GUI启动参数：旧 `--conversation-direct-review` 与自动提交参数互斥，首次启动被拒，未操作网页。v2预启动工作器本来就走直接音频，移除多余旧参数；保留失败日志 `v2_gui_single_ab_online_01.stderr.log`。
2. `20261205_191318_422985`：A/B真实重新录制，页面进度分别0-59与0-58，均100%。耳机输出loopback，不是麦克风。表单失败后向上空滚12次，最终保留停止。不是后来的人工失焦造成。已保存完整录音与GPU笔记，不重录。
3. 缩小识别缺标题会提前返回：现在回退原尺寸；导航按模糊关键词组合，缺少锚点不再自动当作已越过表单。实际失败截图GPU回放通过，方向为down、单项字段及50字符下限核验。
4. `20261205_192049_447096`：表单定位已通过，但结果后核题号上滚，旧白色像素缓存仍错误通过。`conversation_form_prefetch.reuse` 的v2分支现在必须在当前画面重新读真实语义控件；页首拒绝旧表单几何，再向下定位。保留已核验schema作解释上下文，不复用旧坐标。
5. `20261205_192933_403132`：扫描提速已实测；真实Both Good点击后被OCR读作Both Gghd等而漏选项。局部检测外框还包含阴影，扩大裁切并不可靠。改从实际文字取得完整控件边框；该反例两次线性放大2倍和4倍实际都读Both Ggnd、置信度约0.949，才使用已核验的有界标签变体。只在v2当前完整评分行，保留原读数，不推广到题号或A/B字母。
6. 灰色填充约V236，原选中规则仍判unknown。v2独立读取中性真实控件的宽面积灰填充、低白底比例和其他三项清空证据，独立于模型想选什么。真实点击前后GPU回放分别none与Both Good selected；不再次点击已选项。
7. 自动提交仍要求旧 `order_consistent`：v2新入口接受已授权、同题/哈希/实现绑定、一次AB、实际GPU驻留和具体理由的有效候选；不把未做的换序标为通过，不伪造模型准确率资格。未授权或其他题型维持原规则。

截至本文件初稿：49项v2专项通过；本轮最后一次GUI恢复仍在运行，是否真正提交和换题，以后续机器收据与PDF补充为准。此前785项完整回归通过，当前这些新改动仍需重新跑原有检查；不得沿用旧通过报告冒充本轮完整验收。

## 最终现场结果（2026-12-05 19:41 UTC）

`20261205_193855_882430` 已由GUI助手自动恢复同题录音与结果、保留页面现有Both Good、慢速输入106字符理由并单次Submit。收据 `submit_attempt.json` 为 `confirmed_new_question`：16453612 / 34150 → 16453547 / 35387。新题仍0%，一题限制后助手显示已完成，没有继续播放。

最后恢复轮169.561秒：页首/扫描恢复12.647秒、题号绑定0.171秒、录音/结果恢复及预定位12.312秒、结果交接0.082秒、重新绑定真实表单40.665秒、选项确认/理由定位/慢速输入94.754秒、提交和确认换题8.930秒。此轮未新录音、未新调用模型，不是本版从零完整首听到提交的连续时长。

从本轮首次有效GUI执行到成功，含三次停止、修复和用户反馈等待共1706.953秒；第一次命令参数启动被拒另有日志，不把这段开发排查当正常生产时长，也不把最后恢复轮写成首次无故障。

最终51项v2专项检查通过。本轮再次完整执行固定GPU OCR回归入口，历史785个唯一测试覆盖（共用组6项跳过）及三道历史GPU OCR＋虚拟输入回放通过；开发检查367.590秒。源码检查期间未变，原版871个基线文件哈希未变。最终机器记录 `artifacts/v2_online_update_2026-12-05.json`，八页PDF `output/pdf/task_type_handbook_2026-12-05_v2_online_update.pdf`。
