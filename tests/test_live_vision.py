import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from actions.screen_processor import (
    _LiveCaptureWorker,
    _encode_live_frame,
    _signature_from_array,
    frame_change_score,
)
from memory import config_manager


class LiveVisionSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp_dir.name) / "api_keys.json"
        self.config_path.write_text(
            json.dumps({"gemini_api_key": "preserved"}), encoding="utf-8"
        )
        self.file_patch = patch.object(config_manager, "CONFIG_FILE", self.config_path)
        self.dir_patch = patch.object(
            config_manager, "CONFIG_DIR", Path(self.temp_dir.name)
        )
        self.file_patch.start()
        self.dir_patch.start()

    def tearDown(self):
        self.file_patch.stop()
        self.dir_patch.stop()
        self.temp_dir.cleanup()

    def test_defaults_are_live_screen_at_one_fps(self):
        settings = config_manager.get_live_vision_settings()
        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["source"], "screen")
        self.assertEqual(settings["capture_fps"], 60.0)
        self.assertEqual(settings["max_fps"], 1.0)
        self.assertEqual(settings["max_width"], 3840)
        self.assertEqual(settings["jpeg_quality"], 92)

    def test_values_are_clamped_and_source_validated(self):
        self.config_path.write_text(
            json.dumps(
                {
                    "live_vision": {
                        "enabled": False,
                        "source": "telescope",
                        "capture_fps": 240,
                        "max_fps": 30,
                        "max_width": 99999,
                        "jpeg_quality": 200,
                        "check_interval_s": 0.001,
                        "heartbeat_s": 999,
                        "change_threshold": -5,
                    }
                }
            ),
            encoding="utf-8",
        )
        settings = config_manager.get_live_vision_settings()
        self.assertFalse(settings["enabled"])
        self.assertEqual(settings["source"], "screen")
        self.assertEqual(settings["capture_fps"], 60.0)
        self.assertEqual(settings["max_fps"], 1.0)  # Live API video limit
        self.assertEqual(settings["max_width"], 7680)
        self.assertEqual(settings["jpeg_quality"], 98)
        self.assertEqual(settings["check_interval_s"], 0.05)
        self.assertEqual(settings["heartbeat_s"], 30.0)
        self.assertEqual(settings["change_threshold"], 0.5)

    def test_save_round_trips_without_dropping_other_keys(self):
        config_manager.save_live_vision_settings(
            {"enabled": True, "source": "camera"}
        )
        settings = config_manager.get_live_vision_settings()
        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["source"], "camera")
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["gemini_api_key"], "preserved")


class FrameChangeScoreTests(unittest.TestCase):
    def test_identical_frames_score_zero(self):
        sig = np.full((90, 160), 120, dtype=np.uint8)
        self.assertEqual(frame_change_score(sig, sig.copy()), 0.0)

    def test_missing_signature_counts_as_changed(self):
        sig = np.zeros((90, 160), dtype=np.uint8)
        self.assertEqual(frame_change_score(None, sig), 255.0)

    def test_small_strong_change_is_not_averaged_away(self):
        before = np.full((90, 160), 100, dtype=np.uint8)
        after = before.copy()
        after[40:55, 70:95] = 240  # a dialog opening on a still screen
        self.assertGreater(frame_change_score(before, after), 2.0)

    def test_signature_from_array_samples_any_resolution(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)  # 4K
        frame[:, 1920:] = 255
        sig = _signature_from_array(frame)
        self.assertEqual(sig.shape, (90, 160))
        self.assertLess(int(sig[:, :40].mean()), 10)
        self.assertGreater(int(sig[:, -40:].mean()), 245)

    def test_capture_worker_keeps_only_newest_frame_and_stats(self):
        worker = _LiveCaptureWorker("screen", 60)
        sig = np.zeros((90, 160), dtype=np.uint8)
        worker._store(b"old", (3840, 2160), "RGB", sig)
        worker._store(b"new", (3840, 2160), "RGB", sig)
        raw, size, mode, _sig, _at, seq = worker.latest(timeout=0.1)
        self.assertEqual(raw, b"new")
        self.assertEqual(size, (3840, 2160))
        self.assertEqual(seq, 2)
        stats = worker.stats()
        self.assertEqual(stats["target_fps"], 60.0)
        self.assertEqual(stats["resolution"], "3840x2160")
        self.assertEqual(stats["frames_captured"], 2)

    def test_encode_live_frame_returns_jpeg_and_signature(self):
        PIL = __import__("PIL.Image", fromlist=["Image"])
        img = PIL.new("RGB", (1920, 1080), (30, 60, 90))
        jpeg, signature = _encode_live_frame(img, quality=80, max_width=1280)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))  # JPEG magic
        self.assertEqual(signature.shape, (90, 160))
        self.assertEqual(signature.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()


class _FakeVisionLLM:
    caps = {"vision": True, "tools": False, "tool_format": None, "max_tools": None}

    async def chat(self, messages, tools=None, *, stream=True):
        yield {"text": "seen"}


class PipelineLiveVisionTests(unittest.TestCase):
    def test_latest_live_frame_attaches_to_next_turn_and_is_consumed(self):
        from providers.engine_pipeline import PipelineEngine

        async def run():
            engine = PipelineEngine(_FakeVisionLLM())
            self.assertTrue(engine.caps["live_vision"])
            await engine.send_realtime_input(video=b"frame-one")
            await engine.send_realtime_input(
                video={"data": b"frame-two", "mime_type": "image/jpeg"}
            )
            self.assertEqual(engine._video_frames_received, 2)
            await engine.send_client_content(
                turns={"role": "user", "parts": [{"text": "what is on screen?"}]}
            )
            await asyncio.sleep(0.05)
            user = [m for m in engine._history if m["role"] == "user"][-1]
            images = [
                part for part in user["content"] if part.get("type") == "image_url"
            ]
            self.assertEqual(len(images), 1)
            self.assertIn(
                base64.b64encode(b"frame-two").decode(),
                images[0]["image_url"]["url"],
            )
            self.assertIsNone(engine._latest_video_frame)

            # A newer frame replaces the old one in history, not stacks.
            await engine.send_realtime_input(video=b"frame-three")
            await engine.send_client_content(
                turns={"role": "user", "parts": [{"text": "and now?"}]}
            )
            await asyncio.sleep(0.05)
            all_images = [
                part
                for m in engine._history
                if isinstance(m.get("content"), list)
                for part in m["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            self.assertEqual(len(all_images), 1)
            self.assertIn(
                base64.b64encode(b"frame-three").decode(),
                all_images[0]["image_url"]["url"],
            )
            await engine.close()

        asyncio.run(run())


class BargeInDetectorTests(unittest.TestCase):
    def test_fires_after_required_consecutive_blocks_with_preroll(self):
        from core.echo import BargeInDetector

        detector = BargeInDetector(preroll_blocks=2)
        self.assertIsNone(detector.feed(b"echo1", False, 3))
        self.assertIsNone(detector.feed(b"echo2", False, 3))
        self.assertIsNone(detector.feed(b"ruko", True, 3))
        self.assertIsNone(detector.feed(b"ye", True, 3))
        replay = detector.feed(b"band", True, 3)
        self.assertEqual(replay, [b"echo1", b"echo2", b"ruko", b"ye", b"band"])
        self.assertEqual(detector.run, 0)

    def test_non_consecutive_speech_never_fires(self):
        from core.echo import BargeInDetector

        detector = BargeInDetector()
        for verdict in (True, True, False, True, True, False):
            self.assertIsNone(detector.feed(b"x", verdict, 3))

    def test_pipeline_engine_reports_barge_in(self):
        from providers.engine_pipeline import PipelineEngine

        engine = PipelineEngine(_FakeVisionLLM())
        self.assertTrue(engine.caps["barge_in"])


class DynamicPauseDetectorTests(unittest.TestCase):
    def test_short_command_ends_quickly(self):
        from core.pause import DynamicPauseDetector

        d = DynamicPauseDetector()
        self.assertFalse(d.feed(True, 400))       # "ruko"
        self.assertFalse(d.feed(False, 700))      # brief pause: not yet
        self.assertTrue(d.feed(False, 100))       # 800 ms total: done

    def test_long_speech_with_resumed_pauses_waits_longer(self):
        from core.pause import DynamicPauseDetector

        d = DynamicPauseDetector()
        d.feed(True, 4000)                        # long instruction
        self.assertFalse(d.feed(False, 900))      # thinking pause
        d.feed(True, 2000)                        # resumes
        self.assertGreaterEqual(d.required_silence_ms, 1300)
        self.assertFalse(d.feed(False, 1200))     # still waiting
        self.assertTrue(d.feed(False, 600))       # 1800 ms: finished

    def test_never_ends_before_speech_starts(self):
        from core.pause import DynamicPauseDetector

        d = DynamicPauseDetector()
        self.assertFalse(d.feed(False, 5000))
        self.assertFalse(d.feed(True, 100))       # cough-length
        self.assertFalse(d.feed(False, 5000))

    def test_turn_tuning_defaults_are_patient(self):
        from memory import config_manager

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                config_manager, "load_api_keys", return_value={}
            ):
                tuning = config_manager.get_turn_tuning()
        self.assertTrue(tuning["enabled"])
        self.assertEqual(tuning["silence_ms"], 1400)
        self.assertEqual(tuning["end_sensitivity"], "low")
