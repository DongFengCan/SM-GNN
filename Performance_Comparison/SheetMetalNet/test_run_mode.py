import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def load_train_module():
    train_path = Path(__file__).resolve().parent / "Train.py"
    spec = importlib.util.spec_from_file_location("sheet_metal_net_train_for_tests", train_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RunModeTests(unittest.TestCase):
    def test_same_dataset_signature_resumes_existing_checkpoint(self):
        train = load_train_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "run"
            run_dir.mkdir()
            (run_dir / "latest_checkpoint.pth").write_bytes(b"checkpoint")
            (run_dir / "dataset_paths.json").write_text(
                json.dumps({"dataset_signature": "same"}),
                encoding="utf-8",
            )
            args = argparse.Namespace(resume=False, overwrite_output=False)

            train.resolve_run_mode(run_dir, args, "same")

            self.assertTrue(args.resume)
            self.assertTrue((run_dir / "latest_checkpoint.pth").exists())

    def test_changed_dataset_signature_archives_old_run_and_starts_fresh(self):
        train = load_train_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "run"
            run_dir.mkdir()
            (run_dir / "latest_checkpoint.pth").write_bytes(b"checkpoint")
            (run_dir / "dataset_paths.json").write_text(
                json.dumps({"dataset_signature": "old"}),
                encoding="utf-8",
            )
            args = argparse.Namespace(resume=False, overwrite_output=False)

            train.resolve_run_mode(run_dir, args, "new")

            self.assertFalse(args.resume)
            self.assertTrue(run_dir.exists())
            self.assertFalse((run_dir / "latest_checkpoint.pth").exists())
            archived = list(Path(temp_dir).glob("run_stale_dataset_*"))
            self.assertEqual(len(archived), 1)
            self.assertTrue((archived[0] / "latest_checkpoint.pth").exists())


if __name__ == "__main__":
    unittest.main()


