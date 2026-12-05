# 2026-12-05 V2 真实离线输出反例

仅保存本轮原录音真实模型输出，不把文字样本当成新题声音证据。

- `labeled_audio_observations.json`：Prompt16453691 / Run34150，首批原录音推理完整输出A、B、contrast标签而非JSON括号，旧解析失败。现在只接受唯一、完整、原顺序的三段，不补缺段或改原文。
- `delivery_word_response.json`：Prompt16453612 / Run34150，真实单次文字比较选A，但口语词汇检查因delivery停止；仅换成phrasing，不改选择、依据或优势强弱。
- `smart_apostrophe_response.json`：Prompt16453691 / Run34150，真实比较选A，但B’s弯引号被ASCII检查拒绝；等义转换为直引号，键盘保护不放宽。

源目录分别为 `artifacts/v2_recent_ties_20261205_221201` 与 `artifacts/v2_recent_ties_20261205_221541`。原WAV哈希、完整音频模型输出、失败日志与后续重测结果留在本地原目录，未删除失败记录。对应生产解析及措辞回归已纳入69项V2专项。
