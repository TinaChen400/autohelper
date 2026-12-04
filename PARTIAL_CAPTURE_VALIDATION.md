# Partial capture and audio assembly — offline validation

`conversation_partial_capture.py` implements a bounded partial-capture coordinator with an injected capture adapter, plus 16-bit mono/stereo PCM assembly. It does not import desktop input, access remote pages, start recorders, or invoke a model.

Contract:
- Each Segment must retain original WAV path, complete Prompt/Run identity, player A/B, total duration, and independently verified sample-to-player origin.
- `mapping_verified=True` is an adapter assertion requiring calibrated sample alignment. Do not set it from OCR page clocks or `recovery_plan.json`; those are proposals only.
- The coordinator requests only missing intervals plus overlap. It does not silently replace the entire recording. When even minimal alignment overlap would require a complete rerecord, it reports blocked_insufficient_overlap.
- Candidate files are preserved. Attempt manifests retain requested ranges, accepted/rejected state, candidate path/hash, source hashes, and remaining missing samples.
- Every available overlap must be at least 250 ms, contain nontrivial energy, and pass waveform correlation and raw error checks. Both sides of a middle repair are checked. Wrong identity/player/duration, drift/shift, format mismatch, silence, and no-overlap replacements are rejected.
- Original samples take precedence. Only uncovered samples are filled: no duplicate overlap, implicit resampling, or automatic normalization.
- Output WAV is created only after complete verified sample coverage. Existing output or manifest is never overwritten. Failures are bounded and keep evidence.

Three offline rounds completed:
1. Front/middle/tail recovery with exact sample-by-sample comparison.
2. Adversarial identity, time shift, DC jump, silence, format, corruption, no-overlap, no-response/budget, and overwrite cases.
3. Fifteen randomized stereo cases at 8 kHz, 16 kHz, and 48 kHz with varied middle gaps.

Combined relevant suite: 72 test methods passed (randomized method covers 15 extra scenarios).

Remaining live integration boundary:
The existing ConversationAuto.record still uses its original complete-capture path. The new coordinator is not automatically enabled there: the current remote setup has not established independently verified PCM-to-page mapping. A real capture/seek adapter must provide that evidence before local repair can replace whole-capture behavior. No remote or real model test was run, and no running assistant/guardian was restarted.
