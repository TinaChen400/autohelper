"""Nonblocking previews from immutable captures; no webpage or mouse access."""
import time
import wave


class LocalReplayDriver:
    local_recordings = True

    def __init__(self, flow, actions, clock=time.monotonic, *, short_pause_rng=None, backend=None):
        self.flow, self.queue, self.clock = flow, list(actions), clock
        self.active = None
        self.completed = []
        self.short_pause_rng = short_pause_rng
        self.backend = backend
        self.next_replay_at = 0

    @property
    def pending(self):
        return self.active is not None or bool(self.queue)

    def extend(self, actions):
        self.queue.extend(actions)
        self.progress()

    def progress(self):
        from audio_lab.durable_io import write_json
        write_json(self.flow.folder / 'replay_progress.json', {
            'source': 'saved_recordings',
            'pending': [a.to_dict() for a in self.queue],
            'active': self.active['action'].to_dict() if self.active else None,
            'completed': self.completed,
        })

    def sound(self):
        if self.backend is None:
            import winsound
            self.backend = winsound
        return self.backend

    def tick(self):
        process = getattr(self.flow, 'analysis_process', None)
        if self.flow.event.is_set() or process is not None and process.poll() is not None:
            self.queue.clear()
            self.stop()
            return
        now = self.clock()
        if self.active:
            if now < self.active['until']:
                return
            action = self.active['action']
            self.sound().PlaySound(None, 0)
            self.completed.append({**action.to_dict(), 'source': 'saved_recordings'})
            self.active = None
            self.next_replay_at = now + (self.short_pause_rng.uniform(.4, 1.2) if self.short_pause_rng else .5)
            self.progress()
            return
        if not self.queue or now < self.next_replay_at:
            return
        action = self.queue.pop(0)
        source = self.flow.folder / (action.player + '.wav')
        target = self.flow.folder / (action.player + '_short_listen.wav')
        with wave.open(str(source), 'rb') as audio:
            rate = audio.getframerate()
            start = min(audio.getnframes(), round(action.start * rate))
            end = min(audio.getnframes(), round(action.end * rate))
            if end <= start:
                raise RuntimeError('Saved short-listen interval is empty')
            audio.setpos(start)
            frames, params = audio.readframes(end - start), audio.getparams()
        with wave.open(str(target), 'wb') as audio:
            audio.setparams(params)
            audio.writeframes(frames)
        # Readiness/cancellation wins even if it changed during WAV slicing.
        if self.flow.event.is_set() or process is not None and process.poll() is not None:
            self.queue.clear()
            self.progress()
            return
        backend = self.sound()
        backend.PlaySound(str(target), backend.SND_FILENAME | backend.SND_ASYNC | backend.SND_NODEFAULT)
        self.active = {'action': action, 'until': self.clock() + (end - start) / rate}
        self.flow.status(f'短听已录音 {action.player} · {action.start:.1f}–{action.end:.1f} 秒；后台分析继续。')
        self.progress()

    def stop(self):
        if self.active:
            self.sound().PlaySound(None, 0)
            self.active = None
        self.progress()

    stop_fast = stop
