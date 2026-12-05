import unittest

from test import _select_checkpoint


class CheckpointSelectionTest(unittest.TestCase):
    def test_best_does_not_match_parent_directory_name(self):
        paths = [
            "/runs/last4_from_best8/checkpoints/last.ckpt",
            "/runs/last4_from_best8/checkpoints/best_epoch=3.ckpt",
        ]
        self.assertEqual(_select_checkpoint(paths, "best"), paths[1])

    def test_exact_checkpoint_stem_is_supported(self):
        paths = [
            "/runs/experiment/checkpoints/best_epoch=2.ckpt",
            "/runs/experiment/checkpoints/best_epoch=3.ckpt",
        ]
        self.assertEqual(_select_checkpoint(paths, "best_epoch=3"), paths[1])

    def test_missing_best_never_falls_back_to_last(self):
        with self.assertRaises(FileNotFoundError):
            _select_checkpoint(
                ["/runs/from_best8/checkpoints/last.ckpt"], "best"
            )

    def test_last_matches_only_last_filename(self):
        paths = [
            "/runs/last_experiment/checkpoints/best_epoch=3.ckpt",
            "/runs/last_experiment/checkpoints/last.ckpt",
        ]
        self.assertEqual(_select_checkpoint(paths, "last"), paths[1])


if __name__ == "__main__":
    unittest.main()
