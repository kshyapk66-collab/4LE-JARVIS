"""Dynamic pause detection: wait until the speaker has actually finished.

A fixed silence threshold is wrong in both directions. A short command
("ruko") should be answered quickly, but a long instruction is full of
thinking pauses, and cutting in at the first one means answering half a
sentence. So the silence required to end a turn adapts to the utterance
itself:

* longer speech earns a longer wait;
* every pause the speaker resumed from proves their pauses run long, so
  the next wait grows — and never ends sooner than their longest resumed
  pause plus a margin;
* the wait is clamped, so a short command still feels instant and a
  finished long sentence is never held hostage.

Pure logic, no audio: callers classify each block as speech or quiet
(energy VAD in the pipeline engine) and feed durations in milliseconds.
"""


class DynamicPauseDetector:
    """Feed speech/quiet blocks; returns True once, when the turn ends."""

    MIN_SILENCE_MS = 700.0
    MAX_SILENCE_MS = 2000.0
    BASE_SILENCE_MS = 750.0
    RESUMED_PAUSE_MS = 300.0  # a quiet stretch this long counts as a pause

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._speech_ms = 0.0
        self._quiet_ms = 0.0
        self._pauses_resumed = 0
        self._longest_resumed_pause_ms = 0.0
        self._started = False

    @property
    def started(self) -> bool:
        return self._started

    @property
    def speech_ms(self) -> float:
        return self._speech_ms

    @property
    def quiet_ms(self) -> float:
        return self._quiet_ms

    @property
    def required_silence_ms(self) -> float:
        """Silence that must pass, right now, before the turn is over."""
        required = self.BASE_SILENCE_MS
        if self._speech_ms > 6000:
            required += 450
        elif self._speech_ms > 3000:
            required += 250
        elif self._speech_ms > 1500:
            required += 100
        required += min(600.0, self._pauses_resumed * 200.0)
        if self._longest_resumed_pause_ms > 600:
            required = max(
                required, self._longest_resumed_pause_ms + 400.0
            )
        return max(
            self.MIN_SILENCE_MS, min(self.MAX_SILENCE_MS, required)
        )

    def feed(self, is_speech: bool, duration_ms: float) -> bool:
        """One classified block. True means: the speaker has finished."""
        duration_ms = max(0.0, float(duration_ms))
        if is_speech:
            if self._started and self._quiet_ms >= self.RESUMED_PAUSE_MS:
                # They paused, then kept going: their pauses run at least
                # this long, so wait longer next time.
                self._pauses_resumed += 1
                self._longest_resumed_pause_ms = max(
                    self._longest_resumed_pause_ms, self._quiet_ms
                )
            self._speech_ms += duration_ms
            self._quiet_ms = 0.0
            if self._speech_ms >= 250:
                self._started = True
            return False
        if not self._started:
            return False
        self._quiet_ms += duration_ms
        return self._quiet_ms >= self.required_silence_ms
