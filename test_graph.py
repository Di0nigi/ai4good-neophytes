"""
Evaluate a trained SAGRNet (graph) checkpoint on its test split.

    python test_graph.py exp_name=<run directory in lightning_logs/> data=<training data config> model=sagrnet
    python test_graph.py exp_name=<run> data=... model=sagrnet ckpt_type=best

`test.py` is the counterpart of this script for the segmentation models.
The data and model configs must be the ones the run was trained with (they
rebuild the graph pipeline); `exp_name` selects the run whose checkpoint is
loaded. `ckpt_type` is 'last' (final epoch) or 'best' (highest val_f1).

The graph propagation settings can be overridden at evaluation time without
touching the checkpoint, e.g. to compare with and without smoothing:

    python test_graph.py exp_name=<run> data=... model=sagrnet \
        model.graph_config.use_prediction_node_label_propagation=False

Besides the node-level metrics the LightningModule logs, a second pass maps
the node predictions back to pixels (each segment is filled with its node's
predicted class) and scores them against the reference mask with the same
confusion-matrix code as ``test.py``. Only these pixel-level numbers are
comparable with the segmentation models; the JSON with them is written to
``lightning_logs/<exp_name>/pixel_metrics_<ckpt_type>.json``.
"""

import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="configs", config_name="test_graph")
def main(cfg: DictConfig) -> None:
    # # load only the elevation rasters the model actually consumes
    if "dsm" in cfg.model.in_channels:
        cfg.data.load_dsm = True
    if "dtm" in cfg.model.in_channels:
        cfg.data.load_dtm = True
    if "ndsm" in cfg.model.in_channels:
        cfg.data.load_ndsm = True
    if cfg.model.graph_config.get("use_phenology", False):
        cfg.data.load_auxiliary = True
    print(OmegaConf.to_yaml(cfg))

    # # Imports inside main: hydra resolves the config before torch/cuda start up,
    # # so a config typo fails in seconds instead of after the import overhead.
    import os
    import time

    import pytorch_lightning as pl
    import torch
    import torch.multiprocessing

    from datasets.graph_data import NeophyteGraphDataModule
    from models.sagr import HybridResNet18GNN, propagate_node_labels
    from utils.transform_utils import get_transforms

    torch.multiprocessing.set_sharing_strategy("file_system")
    torch.set_float32_matmul_precision("medium")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% data: the same datamodule as training; the test split is evaluated
    test_transforms = get_transforms(
        cfg.data.test_transforms, cfg.data.transforms_additional_targets
    )
    dsm_transforms = get_transforms(cfg.data.dsm_transforms, toTensor=False)
    ndsm_transforms = get_transforms(cfg.data.ndsm_transforms, toTensor=False)

    dataModule = NeophyteGraphDataModule(
        image_dirs=cfg.data.image_dir,
        classes=cfg.data.classes,
        transform_train=test_transforms,
        transform_val=test_transforms,
        transform_test=test_transforms,
        dsm_transform=dsm_transforms,
        ndsm_transform=ndsm_transforms,
        dataset_stats=cfg.data.dataset_stats,
        weighted_sampling=cfg.data.weighted_sampling,
        cap_quantile=cfg.data.cap_quantile,
        lift_quantile=cfg.data.lift_quantile,
        bg_fraction=cfg.data.bg_fraction,
        min_strat_images=cfg.data.min_strat_images,
        value_mapping=cfg.data.value_mapping,
        ignore_index=cfg.data.ignore_index,
        load_auxiliary=cfg.data.load_auxiliary,
        load_dsm=cfg.data.load_dsm,
        load_dtm=cfg.data.load_dtm,
        load_ndsm=cfg.data.load_ndsm,
        few_shot_k=cfg.data.few_shot_k,
        few_shot_mode=cfg.data.few_shot_mode,
        few_shot_bg_k=cfg.data.few_shot_bg_k,
        max_nodata_frac=cfg.data.max_nodata_frac,
        val_few_shot_k=cfg.data.val_few_shot_k,
        val_few_shot_mode=cfg.data.val_few_shot_mode,
        val_few_shot_bg_k=cfg.data.val_few_shot_bg_k,
        load_into_ram=cfg.data.load_into_ram,
        batch_size_train=cfg.data.batch_size_test,
        batch_size_val=cfg.data.batch_size_test,
        batch_size_test=cfg.data.batch_size_test,
        num_workers=cfg.data.num_workers,
        graph_felzenszwalb=cfg.model.graph_config.felzenszwalb,
        graph_cache_dir=cfg.data.get("graph_cache_dir", "./graph_cache"),
        graph_cache_train=cfg.data.get("graph_cache_train", False),
        graph_kdtree_radius=cfg.model.graph_config.graph_kdtree_radius,
        graph_use_phenology=cfg.model.graph_config.get("use_phenology", True),
    )
    dataModule.prepare_data()
    dataModule.setup()
    print("# Test imgs:  ", len(dataModule.test_dataset))

    # %% checkpoint: 'last' (final epoch) or 'best' (highest val_f1).
    # # exp_name accepts a run directory name inside log_dir, an absolute run
    # # directory, or an absolute checkpoint file.
    ckpt_type = cfg.get("ckpt_type", "last")
    exp_name = cfg.exp_name
    if os.path.isfile(exp_name) and exp_name.endswith(".ckpt"):
        ckpt_path = exp_name
        ckpt_type = os.path.splitext(os.path.basename(exp_name))[0]
        run_dir = os.path.dirname(os.path.dirname(ckpt_path))
    else:
        run_dir = exp_name if os.path.isabs(exp_name) else os.path.join(cfg.log_dir, exp_name)
        ckpts_dir = os.path.join(run_dir, "checkpoints")
        if ckpt_type == "last":
            ckpt_path = os.path.join(ckpts_dir, "last.ckpt")
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(
                    f"No last.ckpt in {ckpts_dir}. Pass exp_name=<run directory> "
                    f"and the data/model configs used for training.\n"
                    f"Available runs: ls {cfg.log_dir}"
                )
        else:
            candidates = sorted(f for f in os.listdir(ckpts_dir) if f.startswith("best_"))
            if not candidates:
                raise FileNotFoundError(f"No best_*.ckpt in {ckpts_dir}")
            ckpt_path = os.path.join(ckpts_dir, candidates[-1])
    print("ckpt_path: ", ckpt_path)

    # # the sanity batch fixes in_channels (phenology/elevation add channels);
    # # the propagation args come from the config, so they can be overridden here
    batch = next(iter(dataModule.test_dataloader()))
    model = HybridResNet18GNN.load_from_checkpoint(
        ckpt_path,
        weights_only=False,
        in_channels=batch.x.shape[1],
        num_classes=cfg.model.num_classes,
        lr=cfg.model.lr,
        use_prediction_node_label_propagation=cfg.model.graph_config.use_prediction_node_label_propagation,
        prediction_node_label_propagation_args=cfg.model.graph_config.prediction_node_label_propagation_args,
    ).to(device)
    model.eval()
    print("Model loaded successfully.")

    # %% test pass: the LightningModule logs test_acc/iou/f1/auc per epoch
    trainer = pl.Trainer(precision=cfg.model.precision, logger=False)
    trainer.test(model=model, datamodule=dataModule)

    metrics = {k: v.item() for k, v in trainer.callback_metrics.items() if k.startswith("test_")}
    print("Test metrics (node level):", metrics)

    # %% pixel-level metrics: each segment is filled with its node's predicted
    # # class and scored against the reference mask with the same code as
    # # test.py, so these numbers are comparable with the segmentation models.
    if cfg.get("pixel_metrics", True):
        import json

        import numpy as np

        from utils.eval_utils import binary_metrics_from_confusion, metrics_from_confusion

        num_classes = cfg.model.num_classes
        test_ds = dataModule.test_dataset
        # # trainer.test may leave the model on a different device; the pixel
        # # pass runs outside Lightning, so place everything explicitly
        model.to(device)

        class _PixelHistDataset(torch.utils.data.Dataset):
            """Per-node histogram of the true pixel classes in each segment.

            That histogram is all the pixel-level confusion matrix needs, and
            it is built in dataloader workers so the Felzenszwalb segmentation
            and raster IO of upcoming tiles overlap with the (fast) GPU pass
            in the main process. It is cached next to the graph cache (same
            key, which covers the transform/felzenszwalb parameters and the
            source files), so only the first evaluation pays the segmentation
            cost; later evaluations load the histograms and skip the rasters.
            """
            def __init__(self, ds, num_classes):
                self.ds = ds
                self.num_classes = num_classes

            def _hist_path(self, idx):
                if getattr(self.ds, "graph_cache_dir", None) is None:
                    return None
                graph_path = self.ds._cache_path(idx)
                return graph_path.parent / (graph_path.stem + "_pixel_hist.npz")

            def __len__(self):
                return len(self.ds)

            def __getitem__(self, idx):
                hist_path = self._hist_path(idx)
                if hist_path is not None and hist_path.exists():
                    with np.load(hist_path) as data:
                        return self.ds[idx], data["hist"]

                sample = self.ds.get_visualization_sample(idx)
                graph = sample["graph"]
                segments = sample["segments"].ravel()
                mask = sample["mask"].ravel().astype(np.int64)
                # ignore + unknown values, as in the node labels
                ok = (mask >= 0) & (mask < self.num_classes)
                hist = np.bincount(
                    segments[ok] * self.num_classes + mask[ok],
                    minlength=graph.num_nodes * self.num_classes,
                ).reshape(graph.num_nodes, self.num_classes)
                if hist_path is not None:
                    temp_path = hist_path.with_suffix(f".tmp{os.getpid()}.npz")
                    np.savez_compressed(temp_path, hist=hist)
                    temp_path.replace(hist_path)
                return graph, hist

        loader = torch.utils.data.DataLoader(
            _PixelHistDataset(test_ds, num_classes),
            batch_size=1,
            num_workers=int(cfg.data.num_workers),
            collate_fn=lambda batch: batch[0],
        )

        # # confusion[true, pred], the convention metrics_from_confusion expects
        confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
        start_time = time.time()
        for idx, (graph, hist) in enumerate(loader):
            x = graph.x.to(device)
            edge_index = graph.edge_index.to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x, edge_index), dim=1)
                if model.use_prediction_node_label_propagation:
                    node_preds = propagate_node_labels(
                        probs, edge_index,
                        **model.prediction_node_label_propagation_args,
                    )
                else:
                    node_preds = probs.argmax(dim=1)

            # # every pixel of a segment counts with its node's prediction:
            # # hist.T @ one_hot(preds) sums the per-node true-class histograms
            # # into the (true, pred) confusion matrix. float32 is exact here:
            # # per-tile entries stay far below 2**24, and the accumulator is int
            hist_t = torch.from_numpy(hist).to(device)
            one_hot = torch.nn.functional.one_hot(node_preds, num_classes)
            confusion += (hist_t.t().float() @ one_hot.float()).round().long()

            if (idx + 1) % 100 == 0:
                done = idx + 1
                rate = done / (time.time() - start_time)
                print(f"pixel metrics: {done}/{len(test_ds)} tiles "
                      f"({rate:.2f} tiles/s, ~{(len(test_ds) - done) / rate / 3600:.1f} h left)")

        conf_np = confusion.cpu().numpy()
        metrics_px = metrics_from_confusion(conf_np)
        metrics_bin = binary_metrics_from_confusion(conf_np)

        print(f"Pixel-level F1-avg-wo0: {metrics_px['F1-avg-wo0']:.4f}  "
              f"F1-avg: {metrics_px['F1-avg']:.4f}  "
              f"IoU-avg-wo0: {metrics_px['IoU-avg-wo0']:.4f}  "
              f"OA: {metrics_px['OA']:.4f}")
        print(f"Pixel-level F1 per class: "
              f"{np.array2string(metrics_px['F1'], formatter={'float_kind': lambda x: f'{x:.3f}'})}")
        # # binary metrics are [background, neophyte] pairs
        print(f"Binary F1 background-vs-neophyte: background {metrics_bin['F1'][0]:.4f}, "
              f"neophyte {metrics_bin['F1'][1]:.4f}")

        def _clean(value):
            array = np.asarray(value, dtype=float).ravel()
            return [None if np.isnan(v) else float(v) for v in array]

        def _scalar(value):
            value = float(value)
            return None if np.isnan(value) else value

        out = {
            "checkpoint": os.path.basename(ckpt_path),
            "unit": "pixel",
            "num_tiles": len(test_ds),
            "F1-avg": _scalar(metrics_px["F1-avg"]),
            "F1-avg-wo0": _scalar(metrics_px["F1-avg-wo0"]),
            "F1": _clean(metrics_px["F1"]),
            "IoU": _clean(metrics_px["IoU"]),
            "Precision": _clean(metrics_px["Precision"]),
            "Recall": _clean(metrics_px["Recall"]),
            # # each binary metric is a [background, neophyte] pair
            "binary": {k: _clean(metrics_bin[k]) for k in ("F1", "IoU", "Precision", "Recall")},
            "confusion": conf_np.tolist(),
        }
        out_path = os.path.join(run_dir, f"pixel_metrics_{ckpt_type}.json")
        os.makedirs(run_dir, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print("Saved pixel metrics to", out_path)


if __name__ == "__main__":
    main()
