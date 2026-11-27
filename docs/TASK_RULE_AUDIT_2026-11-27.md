# 2026-11-27 任务规则审计与版本边界

本表为本次审计后的执行规范。今天明确修改的同一范围规则替代旧规则；其他任务模式和实际表单要求保留。日期较新不能授权跨题复用，也不能把离线结果说成线上成功。

| 范围 | 处理 | 当前规则与程序入口 |
|---|---|---|
| GUI 原有音频评估 | 保留 | task_modes.route_selected_mode 返回原有 RecordedWorkflow；不强套对话题流程。 |
| GUI 对话 A/B | 保留并分型 | integrated_app confirmed_start → route_selected_mode → start_conversation → ConversationAuto.run。标题不能单独判型。 |
| GUI Arena | 保留 | 仍进入 arena_native.open_arena。未知模式不再误落入对话入口。 |
| 双参考 Persona | 保留 | conversation_reference.persona_header_profile：明确身份说明和两个 reference；参考1→参考2→A→B。评人物身份及全程保持。 |
| 单参考 Persona | 独立保留 | 明确 single speaker 才走单人配置；参考1→A→B。不能仅凭缺少参考2推断。 |
| 无参考 Overall＋Rationale | 替代先找表单 | conversation_task_profile.no_reference_start_profile 明确前部说明后先开播；录完再确认实际字段。不能只凭同名标题猜字段。 |
| 五项、七项、真人/AI、发音等旧表单 | 保留 | conversation_form/conversation_schema 按实际字段识别。可见旧维度排除无参考快捷入口。 |
| Start listening 二次全页 OCR/窄几何容差 | 废止旧硬拦 | conversation_auto.ensure_listening_started 绑定本题、A零点、按钮后点击；按下前保留像素变化保护，点击后核验起播。按钮消失按当前真实状态继续。 |
| Play A/B、Resume、Pause | 保留为状态 | 不是新题型；自动播放B时不能再次点击。 |
| B波形识别失败 | 替代猜位置/旧帧重复 | reset_for_recording 新鲜局部观察；仍不明确则完成已有播放后重录，不猜归零坐标。 |
| 同题恢复 | 替代未听完直接停题 | complete_resume_page_playback 先满足当前页面A/B完整播放，再严格核验旧录音/分析身份、时长和哈希；不能复用则本题重录，禁止串题。 |
| 对话模式分析短听 | 替代本地录音复播 | conversation_replay 网页 Play A/B 真实短听，只在结果未就绪时进行。conversation_local_replay 历史工具保留供原有范围/回归，不再是对话生产分支。 |
| 结果后的随机/强制长复听 | 废止 | 缓存结果也先套当前短听策略；结果就绪取消队列、核验暂停后填选。分析异常退出同样停止网页短听。 |
| 历史A/B轮换、接近票差时换上次答案 | 废止 | preference_variety 弱选择已为无操作；不因为连选A/B改变本题判断。旧0.20阈值不是现行依据。 |
| 历史理由相似度 | 替代硬停题 | soft_preference、overall_delivery_review、direct_overall_resolution 仅措辞提示/审计；有本题依据的相似句式可继续。证据、内容和长度检查仍保留。 |
| 理由文字 | 保留并限范围 | 简单口语英文，直接比较可听到的语气、节奏等；Persona只谈身份。不得为多样性捏造；纯时长差不是偏好证据。弯引号只做等义规范化。 |
| 表单回填 | 保留 | 当前题绑定、空白框与定位不变时用已定位字段；保留用户已有文字；读回确认。无rationale字段不填。 |
| 旧STABLE_RELEASE/历史检查点 | 历史归档 | 不作为今天所有题型的当前稳定声明；本次归档以源码SHA256及配套报告为准。 |

## 模型与验证边界

Persona使用本地 WavLM speaker verification 比较参考人物；无参考整体偏好使用 Gemma4音频观察与 Qwen2.5:14b 文本推理，必要时较大音频模型复核。文本推理读取观察，不等同于直接听音频。当前审计没有更换音频模型或评分算法，没有运行新的真实模型推理。

固定测试和三道历史题生产回填回放由 scripts/check_original_audio_regressions.py 执行，报告记录源码SHA256、证据SHA256。真实OCR、虚拟输入与保存模型结果的离线回放，不能证明本版本线上从零开播20秒以内。提速脚本包含虚拟输入及假设服务预算，须与线上计时区别。

此前线上记录 artifacts/resume_online_validation 是同题已听完页面恢复并填选、停在提交前；不是本次审计版本的新题完整线上验证。当前保持仅离线，不点击线上、不提交。

## 归档与后续修改

backups/rules_20261127/pre_audit_source.zip 保存本次审计前源码。audited_source_and_evidence.zip 保存审计后源码、测试夹具、历史回放材料、检查报告与哈希清单；外部 manifest 记录ZIP哈希和完整性核验。

模型权重、虚拟环境和用户运行会话不作为可移植环境整体打包；依赖仍须单独准备。恢复时解压到独立目录核对清单、补齐原环境依赖并跑完整回归，再考虑替换使用目录，不覆盖当前工作树。

后续按题型局部改动；本表及AGENTS同范围今天规则优先。新增线上反例先存证并登记回归。未跑完整回归的修改视作工作版本，归档通过也不能宣称所有分支线上通过。
