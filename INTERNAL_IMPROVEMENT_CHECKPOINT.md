# Internal improvement checkpoint — 2026-10-29

User scope: autonomous code changes and offline tests only. Do not use remote UI, real desktop input, Timer, answer submission, model inference, or assistant/guardian lifecycle operations.

Completed:
- Start listening gate detection, independent second-frame identity/position verification, single click, and playback-response confirmation.
- Play A/B, Pause/Payse/Resume matching and stable origin/header geometry across label changes.
- Explicit outer-gutter page scroll; wait reason feedback; click then move pointer off control.
- Start evidence requires Pause plus origin timer and unchanged duration.
- Verified playback observations persisted to playback_journal.jsonl.
- conversation_capture_evidence.recovery_plan derives provisional page-clock spans and gap replay proposals with overlap. Strict identity/player/duration/source boundaries, no bridging resets, large time gaps, invalid/corrupt entries.
- Flow finalization saves capture recovery_plan.json without changing original audio. This is NOT PCM-alignment validation and NOT authorization for splicing/inference.

Validation: 55 offline tests passed via unittest modules test_conversation_capture_evidence, test_conversation_start, test_conversation_wait_feedback, test_conversation_player_read, test_conversation_listening, test_local_conversation_safety, test_conversation_form.

Remaining:
- Offline partial-capture coordination and PCM overlap-validated assembly are now implemented in conversation_partial_capture.py. See PARTIAL_CAPTURE_VALIDATION.md. Combined 72 test methods passed, including 15 randomized 8/16/48 kHz stereo cases. Live capture/seek adapter and calibrated PCM-to-page mapping are still unavailable; do not claim automatic local repair is active.
- Start listening currently starts first playback before capture setup, so record() still waits/replays whole tracks. Avoid masking this as solved.
- Outer gutter comes from the previously verified fixed layout; additional layouts require evidence-driven geometry validation.
- No current live end-to-end verification; remote is stopped. Do not reopen it.
- Current running app may still contain old imported modules. No restart authorized in this offline-only scope.


## 2026-10-29 22:39 internal review

Reviewed existing-media results before changing code. Fixed a further splice evidence-integrity issue: if an original WAV changes while an injected capture adapter runs, its previous hash must match before accepting assembled PCM. A matching overlap alone cannot authorize changed content outside that overlap. Added adversarial regression; the output is withheld and the attempt is recorded as rejected. Backups: backups/internal_round_20261029_2239.

Validation: 79 targeted tests passed (partial capture/evidence, recorded controls, start transitions, waits, player reading, listening, form and local safety). This is a targeted suite, not a replacement for the prior 97-test real-screenshot report. No remote input, model inference, Timer change, assistant restart, or guardian restart performed. Live mapping/integration limits remain unchanged.

## 2026-10-29 23:09 internal review

Reproduced and fixed a stereo splice-validation defect: a loud correct channel could conceal a quiet shifted channel in pooled correlation/error metrics. Validation now checks every channel independently, rejects dropped signals and altered silent channels, and still supports mono. Added regressions for low-volume shifted channel, channel dropout, and mono partial repair. Targeted suite: 82 tests passed. The first new adversarial test failed on old code and passed after the fix. Backups: backups/internal_round_20261029_2309. No remote operations, Timer changes, model runs, process restarts, or dependency downloads.

## 2026-10-29 23:39 internal review

Checked final PCM publication and failure handling. WAV output is now flushed/fsynced after the header is closed, before a complete/ready manifest can be published. Output I/O failures are recorded explicitly as output_failed with ready_for_inference=false; original clips remain untouched. Added a simulated disk-write failure regression. Targeted suite: 83 tests passed. Backups: backups/internal_round_20261029_2339. No remote interaction, model inference, Timer changes, assistant/guardian lifecycle changes, or downloads. Live integration and model-quality acceptance remain unverified; this internal review does not change those gates.

## 2026-10-30 00:09 internal review

Fixed post-Start-listening transition handling: the initial start gate can remain visible for one or more frames after A enters playback. Its pre-click idle/zero-state validator is no longer reused after the click, preventing false rejection during that rendering transition. Completion still requires gate disappearance, advancing Pause state, unchanged total duration, and a fresh matching question identity. Added three regressions: delayed gate disappearance, changed duration, and missing identity after click. 80 tests passed in the selected non-recorded-image suite. Backup: backups/internal_round_20261030_0009. No remote input, model inference, Timer actions, process restarts, or downloads. Existing live calibration/model-quality limitations remain.

## 2026-10-30 00:39 internal review

Found playback timer polling still used HumanMouse.wait, which waits for input ownership even though reading an unobstructed playback frame sends no input. Replaced waits in end-of-playback polling and post-click origin observation with wait_observation. Cancellation and geometry checks remain enforced by HumanMouse, and all actual input still requires ownership. Added a simulated ownership-denial regression confirming playback 0→1→2 reaches completion without any click or input-ownership wait. 81 tests passed in the selected non-recorded-image suite. Backup: backups/internal_round_20261030_0039. No remote UI, model inference, Timer actions, process changes, or downloads. Occluded/changed frames and unverified live PCM mapping still fail closed.

## 2026-10-30 01:09 internal review

Strengthened complete-recording evidence. wait_end now rejects timer progression faster than the observed monotonic interval plus bounded OCR granularity, and distinguishes a paused in-progress recording from continuous playback. record() now explicitly requests recording checks while preserving its separately confirmed zero-origin evidence, avoiding false failure when the next OCR poll is a few seconds later. Terminal Resume at the total duration remains valid. Added regressions for mid-recording pause, impossible timer jump, and previously confirmed origin. Selected non-recorded-image suite: 84 tests passed. Backups: backups/internal_round_20261030_0109. No remote interaction, Timer actions, models, process lifecycle operations, or downloads; no live-calibration claims.

## 2026-10-30 01:39 final bounded offline review

Hardened recovery journals against syntactically valid JSON scalars (null, booleans, numbers, text, arrays): they now break coverage and count as rejected observations rather than crashing planning. Unknown player names are rejected. Two additional regressions passed. Backups: backups/internal_round_20261030_0139.

Final selected internal suite: 96 tests passed (start transitions, wait feedback, player reading, PCM repair/evidence, listening, local safety, form, quality gate, and live-regression simulations). This suite differs from the earlier 97-test existing-media run; counts are not directly comparable.

The scheduled bounded offline review is concluded after multiple rounds with documented fixes and no current failing selected tests. Further unattended repetition would not establish remote PCM calibration or human-preference accuracy. Real local-recapture integration remains disabled pending independently verified mapping; first-pass capture still uses the original full-capture route. No claim that the whole app is production-ready. No remote UI, Timer actions, assistant/guardian restarts, language/audio model inference, or dependency downloads occurred in this review round.

## 2026-10-30 partial integration and model-quality follow-up

Latest user explicitly authorized existing local models on saved media, superseding the earlier no-model review scope. Wired optional recovery into record(), added file replay and content-aligned producer adapters, a concrete recorder/ReplayDriver interface tested with substitutes, bounded chunk repair including backward repair of missing openings, and provenance-aware model benchmarking. No remote input, Timer operations, assistant/guardian lifecycle changes or downloads. Production adapter is not automatically enabled: independently verified player-clock roots and real recapture PCM compatibility remain unverified.

Saved original A/B reconstructed byte-identically with simulated preroll and imperfect clocks. Fresh controlled benchmark: 48 local text-model requests; direction24/24 versus old23/24, but strict accepted23/abstained1/wrong0 is unchanged. No human-preference accuracy or live auto-submit certification. Earlier screenshot OCR timeout failures were diagnosed and fixed with separate startup and workload-bounded UI budgets. Final related run144 passed; subsequent targeted final53 passed (overlapping counts); separate OCR lifecycle methods passed. Full disclosure and evidence: PARTIAL_INTEGRATION_QUALITY_RESULT.md. Older checkpoint statement that no integration exists is superseded; its warning about unverified live mapping remains applicable.
