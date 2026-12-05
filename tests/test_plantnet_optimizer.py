import unittest
from unittest.mock import patch

from models.plantnet_seg import FrozenPlantNetLinearSegmenter
from models.semseg_plm import SegmentationModel
from tests.test_plantnet_seg import SyntheticTransformerBackbone


class PlantNetDifferentialOptimizerTest(unittest.TestCase):
    def test_optimizer_uses_separate_backbone_and_head_learning_rates(self):
        synthetic = SyntheticTransformerBackbone(num_blocks=4)
        with patch(
            "models.plantnet_seg.FrozenPlantNetLinearSegmenter",
            side_effect=lambda **kwargs: FrozenPlantNetLinearSegmenter(
                backbone=synthetic, **kwargs
            ),
        ):
            model = SegmentationModel(
                "PlantNetLinear", "synthetic/offline", 64, 7, 1e-4,
                in_channels={"image": 3}, optimizer="AdamW", loss="CE",
                unfreeze_last_n_blocks=2, backbone_learning_rate=1e-5,
            )

        optimizer = model.configure_optimizers()
        self.assertEqual([group["name"] for group in optimizer.param_groups],
                         ["backbone", "head"])
        self.assertEqual([group["lr"] for group in optimizer.param_groups],
                         [1e-5, 1e-4])

        backbone_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
        expected_ids = {
            id(p) for block in synthetic.encoder.layer[-2:]
            for p in block.parameters()
        }
        self.assertEqual(backbone_ids, expected_ids)
        self.assertTrue(backbone_ids.isdisjoint(
            {id(p) for p in optimizer.param_groups[1]["params"]}
        ))

    def test_four_block_optimizer_contains_only_final_four_blocks(self):
        synthetic = SyntheticTransformerBackbone(num_blocks=6)
        with patch(
            "models.plantnet_seg.FrozenPlantNetLinearSegmenter",
            side_effect=lambda **kwargs: FrozenPlantNetLinearSegmenter(
                backbone=synthetic, **kwargs
            ),
        ):
            model = SegmentationModel(
                "PlantNetLinear", "synthetic/offline", 64, 7, 1e-4,
                in_channels={"image": 3}, optimizer="AdamW", loss="CE",
                unfreeze_last_n_blocks=4, backbone_learning_rate=1e-5,
            )

        optimizer = model.configure_optimizers()
        backbone_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
        expected_ids = {
            id(p) for block in synthetic.encoder.layer[-4:]
            for p in block.parameters()
        }
        frozen_ids = {
            id(p) for block in synthetic.encoder.layer[:-4]
            for p in block.parameters()
        }

        self.assertEqual(backbone_ids, expected_ids)
        self.assertTrue(backbone_ids.isdisjoint(frozen_ids))
        self.assertEqual([group["lr"] for group in optimizer.param_groups],
                         [1e-5, 1e-4])


if __name__ == "__main__":
    unittest.main()
