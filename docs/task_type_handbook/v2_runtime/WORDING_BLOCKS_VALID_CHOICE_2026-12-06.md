# 有方向性依据却被理由措辞阻塞（2026-12-06）

实际题号16454652 / 35387，目录 `artifacts/conversation_auto/20261206_195652_249221/`。以下保留初次只读诊断；用户随后授权修改V2，修复及离线验证见下文。这一旧题的B和理由不属于用户随后切换的新题。

音频与文字比较完成，decision_assessment 中 context_edge=B、flow_edge=B、uncertainty=low，依据为B节奏更顺、细节重音更清楚。原理由为 `B's smoother rhythm and clearer emphasis on details make it sound more conversational and engaging.`。因措辞规则未通过，程序锁定B及相同fact_id各0，执行一次文字改写，没有换序或重新判断偏好。

改写结果 `B sounds smoother with clear emphasis on details like 'ripped left pocket,' making it more engaging and consistent.` 仍含不符合用户风格的 engaging、consistent；再次核验失败。overall_delivery_review.json 因此 state=unresolved、choice=Unknown、text=null，error=单次结果理由措辞未通过；未重新比较。界面随后错误地笼统显示总体偏好没有可靠结论。19:58:54进入await_preference_review，当前没有后台模型在继续运行。

本题后台总耗时71.547秒；Qwen主调用API9.441秒，锁定选择后的改写约1.218秒。不能把总耗时全部算成多次文字比较；本题comparison_count=1。

后续修复要求：区分“选择证据不足”和“已有方向、措辞待调整”。仅风格词或句式问题不得丢掉已成立的B和本题证据，也不应伪装成模型分不清A/B；在锁定选择与事实的前提下处理措辞，并保留最终有效理由、已有文字与提交保护。不能为通关编造声音差异，也不能直接跳过事实、题号或字段核验。新增此真实原文与改写结果为回归，分别验证原错误复现、修复后的实际生产加载及真实模型结果，不再只凭之前十几题通过就宣称全面稳定。

## 最新范围与误操作记录

20:05:58为更新助手，助手误暂停了用户已经换到的新题运行，保存目录 `artifacts/conversation_auto/20261206_200238_108814`、题号16454175 / 35387，随后关闭了旧助手窗口。这是助手为了更新发起的操作，不是该题自行失败，也不能归因用户鼠标操作。用户随即明确禁止继续Computer Use，只要求修代码；此后没有再调用电脑界面工具、读取当前页面、重开助手或提交。当前网页题号不再假定为任何旧归档，加载更新由用户自行决定。新限制已写入本分支AGENTS.md。

## V2修复

- 主理由提示改为普通动词和实际差别：谁犹豫、停顿多、赶促、重音怎样；只有本题有依据时才指出缺点。A/B直接称呼，不用version等表达，不靠engaging、consistent等泛泛夸奖撑句子。
- 本地仅做可核验的语法整理：完整具体陈述后的泛化效果尾句可删除；保留原有节奏、重音、引述、方向和强弱。带否定的句子、只有空泛夸奖的句子不靠删词伪造有效理由；不添加新听感或新时间点。
- 实际旧原文整理为 `B has a smoother rhythm and clearer stress on details.`，当前题号、B和同一fact_id保持不变，完整生产校验与加载器通过，不需要额外模型改写。实际失败改写中的 `ripped left pocket` 引述也保留，删除空泛尾句后可通过。
- 若文字改写最终仍失败，保存 `rationale_pending` 和已经成立的选择、事实ID；界面说明“选择B的依据已保留，理由待调整”，不再把纯措辞失败描述成没有可靠A/B偏好。没有有效理由时仍禁止自动填写／提交，不放松真实证据和字段保护。
- 修正理由改写器的一处返回值问题：预校验已返回整理后的新对象时，应使用这个返回值，不能再返回未经整理的旧文本。

## 验证

164项V2检查通过。新增反例使用本题原始候选、失败改写、事实与题号，覆盖无需模型的原文整理、引述保留、否定和纯泛句不被删除以骗过校验、B保持而非Unknown、无有效理由不能通过加载／提交；把versions改成clips也不能绕过原有平局上下文核验。新增证据变化反例：只有当前音频、笔记和题号绑定仍一致时才保留已成立的选择，证据变化不能借“只改措辞”保留旧B。

原生产代码配原始模型响应的离线重放通过：固定比较一次，B不变，理由有效，额外改写调用为0，原目录未改。另用保存音频听感笔记做真实Qwen2.5 14B GPU文字推理，B与理由就绪、加载器验证通过；最终源码该次推理25.375秒，一次主比较、无理由补写，不重录、不重新运行Gemma音频模型。其中加载5.310秒、提示词处理16.542秒、生成3.282秒；初稿8.016秒和中稿36.235秒作为历史记录保留，不以较快初稿代替最终实测。实际新理由为 `While A is more hesitant, B's smoother phrasing and playful tone make it feel more natural.`。模型准确性未因此获得独立认证。

初稿验证目录 `artifacts/dec06_casual_rationale_200717/`、中稿目录 `artifacts/dec06_casual_rationale_201309/` 均保留；最终目录为 `artifacts/dec06_casual_rationale_202205/`，真实文字推理日志 `artifacts/dec06_casual_rationale_real_text_final.log`。每轮验证各有一次固定AB文字推理，不能把多轮代码验证混成生产时多次比较。

完整原有回归首次618项中有1项旧表单GPU预读取错误，另有6项既有跳过；三历史表单回放及原分支音频、五档证据核验均通过，套件耗时530.45秒。失败项为 `test_pending_model_short_listen.test_real_current_form_is_prefetched_then_reused_without_second_ocr`，当次未得到screen导致KeyError；未修改该旧代码。之后单独重跑该模块6项全部通过，约4.102秒。原因没有进一步证据，不把它猜成用户操作或已确定的硬件故障，也不把首次报告改为成功。

原始失败报告 `artifacts/dec06_casual_rationale_first_failed_full_report.json` 和复查日志 `artifacts/dec06_casual_rationale_prefetch_recheck.log` 保留。复查后重新校验整套登记源码均未变化，最终综合验收记录为 `artifacts/dec06_casual_rationale_final_acceptance.json`；`full_single_run_passed=false`，`final_composite_acceptance_passed=true`。这是分次补验结论，不是整套单次全通过。

原版代码与基线相同。原版总索引 `docs/task_type_handbook/README.md` 在本轮开始前16:05已有另一项文档变更，因此871项基线中870项一致；本轮没有触碰或回滚那份原版索引。本次没有新题在线提交验收，也没有把旧题B写入当前网页；用户明确禁止Computer Use后无任何界面操作或助手重启。
