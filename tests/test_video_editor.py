import unittest

from actions.video_editor import TOOL, keep_segments, resources_download


class VideoEditorTests(unittest.TestCase):
    def test_tool_declaration_shape(self):
        self.assertEqual(TOOL["name"], "video_editor")
        self.assertIn("auto_edit", TOOL["parameters"]["properties"]["action"]["enum"])

    def test_keep_segments_inverts_silence(self):
        segments = keep_segments(
            10.0, [{"start": 3.0, "end": 5.0}, {"start": 8.0, "end": None}]
        )
        self.assertEqual(segments, [(0.0, 2.85), (5.15, 7.85)])

    def test_download_rejects_non_github_hosts(self):
        with self.assertRaises(RuntimeError):
            resources_download("https://example.com/tool.zip")
        with self.assertRaises(RuntimeError):
            resources_download("http://github.com/tool.zip")


if __name__ == "__main__":
    unittest.main()
