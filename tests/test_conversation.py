import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from mmlm.conversation import MAX_LENGTH, read_manifest, write_example


class ConversationInputTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = write_example(Path(tmp.name) / "例 子")
        self.row = json.loads(self.path.read_text(encoding="utf-8"))

    def read(self):
        self.path.write_text("\n" + json.dumps(self.row), encoding="utf-8")
        return next(read_manifest(self.path))

    def test_standalone_cli(self):
        script = Path(__file__).resolve().parents[1] / "train_conv.py"
        cmd = [sys.executable, "-S", str(script), "--check", "--manifest", str(self.path)]
        result = subprocess.run(cmd, cwd=self.path.parent.parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Validated 1", result.stdout)
        self.assertEqual(self.read()["user_audio_path"], str((self.path.parent / "user.wav").resolve()))

    def test_existing_example_is_untouched(self):
        with self.assertRaises(FileExistsError):
            write_example(self.path.parent)

    def test_speaker_shape(self):
        self.row["x-vector"] = [None, [1.0] * 192]
        self.assertEqual(self.read()["x-vector"][1], [[1.0] * 192])

    def test_contextual_errors(self):
        for field, bad in (
            ("text_with_pad", ["one"]),
            ("user_audio_path", "absent.wav"),
            ("machine_unit", [[1], [2, 3]] + [[1]] * 6),
            ("machine_unit", [[True]] * 8),
            ("machine_unit", [[2048]] * 8),
            ("machine_unit", [[0] * (MAX_LENGTH + 1)] * 8),
            ("x-vector", [None, [0.0]]),
            ("x-vector", [None, [float("inf")] * 192]),
        ):
            with self.subTest(field=field):
                self.row = json.loads(json.dumps(self.row))
                good = self.row[field]
                self.row[field] = bad
                with self.assertRaisesRegex(ValueError, f"conversation.jsonl:2: {field}"):
                    self.read()
                self.row[field] = good

    def test_empty_file(self):
        self.path.write_text("  \n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "empty manifest"):
            list(read_manifest(self.path))

    def test_image_input_is_not_silently_ignored(self):
        for field in ("image", "images", "image_path", "image_paths", "image_url"):
            with self.subTest(field=field):
                self.row[field] = ["圖.jpg"] if field.endswith("s") else "圖.jpg"
                with self.assertRaisesRegex(ValueError, f"conversation.jsonl:2: {field}: image input"):
                    self.read()
                del self.row[field]

    def test_empty_image_placeholders_and_metadata(self):
        self.row.update(id="42", images=[], image=None, image_path="")
        self.assertEqual(self.read()["id"], "42")


if __name__ == "__main__":
    unittest.main()
