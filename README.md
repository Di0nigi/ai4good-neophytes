# AI4Good: Neophyte segmentation from drone orthophotos

Invasive plant species are a main drivers of global biodiversity loss, which is why combating them is a target of the United Nations SDGs. 
Doing so depends on knowing where they grow. 
Segmenting high-resolution aerial imagery is currently the only promising way to detect them automatically over large areas. 
This repository maps six neophyte species per pixel in drone orthophotos using semantic segmentation with PyTorch.

---

| Species | English | German | Height [m] |
|:--------|:--------|:-------|:-----------|
| *Ailanthus altissima* | tree of heaven | Götterbaum | >25 |
| *Rhus typhina* | staghorn sumac | Essigbaum | 6 |
| *Buddleja davidii* | butterfly bush | Sommerflieder | 3 |
| *Reynoutria japonica* | Japanese knotweed | Japanischer Staudenknöterich | 3 |
| *Bunias orientalis* | Turkish wartycabbage | Orientalisches Zackenschötchen | 1.2 |
| *Senecio inaequidens* | narrow-leaf ragwort | Schmalblättriges Greiskraut | 0.6 |

![The six target species, RGB tile and label](docs/species_examples.jpg)

---

## Key challenges

The same species looks different from one site to the next: it is at another phenological stage, has different growing conditions, and grows into another background vegetation. 
A model can therefore work well on tiles from orthophotos it has seen and fail at a site one nearby, which makes cross-site generalisation the first key challenge.

The second one is data scarcity. Annotating neophytes in nadir imagery is hard even for experts. 
For a large number of invasive species there are no labels on high-resolution aerial imagery at all, which puts the task somewhere between few-shot and zero-shot segmentation.

Methods that address these challenges are in high demand.

- open-vocabulary segmentation
- self-supervised backbones
- parameter-efficient fine-tuning
- synthetic supervision from the citizen-science

No limits on creativity here.

---

## 1. Setup

```bash
conda env create -f environment.yml
conda activate ai4good-neophytes
```

The repo expects the datasets next to it, i.e. `../data/` seen from the repo
root. Adjust the paths in `configs/data/split_*.yaml` if yours live elsewhere.

```
Repos/
├── ai4good-neophytes/     <- this repo
└── ...
data/
├── Neophytes/           drone tiles + labels
├── NeophytesCSRaw/      citizen-science photos
└── NeophytesCSCutouts/  plant cut-outs from those
```

---

## 2. The data

> **The datasets are not public.** They are made available confidentially for this
> course only. Do not redistribute them, do not publish them, and do not upload
> them or crops of them anywhere outside the course, including in reports, slides
> or repositories that leave the course.

### 2.1 Drone dataset (`../data/Neophytes/`)

20 sites flown multiple times in 2024 and 2025 across Switzerland, each orthophoto cut into
2048 × 2048 px tiles at roughly 1.5–3 mm ground sampling distance.
41 763 tiles in total, split per site into `train` / `val` / `test`.

```
Neophytes/
├── stats_imagewise.csv              per-tile statistics (see 2.2)
└── <year>/<site>/<split>/
    ├── images/      2048² RGBA GeoTiff, the orthophoto tile
    ├── masks_prep/  2048² 3-band GeoTiff label (see below)
    ├── dsm/         1024² float32, digital surface model [m]
    └── dtm/         16² float32, terrain model [m], from swisstopo swissALTI3D
```

Site folders are `<site>_<flight>`: in `Basel_2_1` the site is `Basel_2` and `_1` is one flight over it, flown on one date. Several flights per site cover different points of the season. The cross-validation folds are defined on sites, so all flights of a site are held out together.

The label tile carries three bands:

| band | meaning | values |
|------|---------|--------|
| 1 | class | `0` background, `1–6` species, `254` and `255` excluded |
| 2 | canopy density | `0` unknown, `10…100` percent cover in steps of 10 |
| 3 | phenological phase | `0` unknown, `1` non-flowering, `2` flowering, `3` fruiting, `4` excluded |

`254` and `255` are mapped to `ignore_index` (`-1`) by `value_mapping` in `configs/data/data.yaml`: those pixels contribute neither to the loss nor to any metric. 
Bands 2 and 3 are only loaded when `load_auxiliary: True`; they drive the per-condition breakdown in `test.py` ("how well is a species found while it flowers?").

Elevation is optional. `nDSM = DSM − DTM` is the height of an object above the ground, an additional channel that carries information the orthophoto does not: how tall a plant is. The model configs
`model_neophytes_mit_b2_ndsm.yaml` (fused into the pretrained encoder) and `model_neophytes_mit_b2_ndsm_concat.yaml` (concatenated to RGB) show both ways of feeding it in. 
Mind the resolutions: the DSM comes from the photogrammetric reconstruction at 1024² per tile, half the linear resolution of the orthophoto, while the DTM is [swissALTI3D](https://www.swisstopo.admin.ch/en/height-model-swissalti3d), the national terrain model of swisstopo at 0.5 m resolution, resampled onto the tile grid at 16² per tile.
Both are interpolated up to the image grid. 
Nothing forces you to use them combined, `in_channels` can just as well ask for `dsm` or `dtm` alone.

> `stats_imagewise.csv`
> Table with one row per tile indicating the pixel count and area per class (split by phenological phase) and the size of the empty orthophoto margin. 
> Weighted sampling and few-shot selection use it, so they never have to open a tile to know what is inside.
> Regenerate it after adding / modifying tiles with `dataset_stats.py`

### Download a small local subset over SSH

From the repository root, preview the transfer first (metadata only):

```bash
python download_subset.py --host USER@SERVER --remote-root /absolute/path/to/Neophytes --dry-run
```

Remove `--dry-run` to download. SSH config aliases also work. Python 3.9+ is
required locally and on the server; no extra Python packages are needed. The
script downloads **at most 100 RGB tiles total**, spread across splits and sites,
with their masks and available DSM/DTM tiles. Use `--count 30` for fewer images.
The printed size includes companion rasters, which can still be substantial.

The default destination is `../data/Neophytes`. Its year/site/split/layer tree
and original filenames are preserved. The script refuses a nonempty destination,
so repeated runs cannot silently accumulate images. An interrupted transfer may
leave partial files; use a new empty destination for the next attempt.

`stats_imagewise.csv` contains only the downloaded tiles, with image and mask
paths rewritten to their absolute local locations. Other CSVs are copied in their
original locations unchanged (they may still describe the full dataset). A blank
`S_inaequidens_px` header in the supplied statistics is repaired in the local copy.

**Use the generated `subset_paths.yaml` overrides**: the loader matches CSV paths
exactly, so relative paths from the original configs will not match these absolute
paths. This launcher applies the local paths while retaining the normal local
split transforms, classes, and model defaults:

```bash
python - <<'PYTHON'
import json
import subprocess
import sys
from pathlib import Path

paths = json.loads(Path('../data/Neophytes/subset_paths.yaml').read_text())
overrides = [f'data.dataset_stats={json.dumps(paths["dataset_stats"])}']
for split, folders in paths['image_dir'].items():
    overrides.append(f'data.image_dir.{split}={json.dumps(folders)}')
subprocess.run([sys.executable, 'train.py',
                'data=neophytes_split_local_train_1024',
                'data.num_workers=0', 'data.batch_size_train=1',
                *overrides], check=True)
PYTHON
```

For direct dataset/datamodule use, read the same file as YAML (or JSON) and pass
`image_dir` and `dataset_stats` to the existing constructors. This small subset is
for local debugging; it does not reproduce full-data evaluation or CV folds.

### 2.2 Citizen-science data

Two additional sources are provided as raw material. Whether and how to use them is up to you.

```
NeophytesCSRaw/                      ~26 GB
├── gsd.csv                          per photo: estimated resolution, mask coverage, keep flag
├── images/<NN_Genus_species>/*.jpg  iNaturalist photos (research grade, CC licensed)
└── masks/<NN_Genus_species>/mask_*.png  plant segmentation mask per photo

NeophytesCSCutouts/                  ~6.6 GB
├── README.md                        folder description, cutouts.csv columns, licences
├── species_overview.csv             the 53 species: invasive or look-alike, confounders
├── cutouts.csv                      index with one row per cut-out
└── <NN_Genus_species>/*.png         RGBA cut-out, transparent outside the plant
```

---

## 3. Quickstart

```bash
# 1: Random tile split inside every site (no unseen site)
python train.py data=neophytes_split_local_train_1024 model=model_neophytes_mit_b2

# 2: evaluate it (exp_name = the directory automatically created under lightning_logs/)
python test.py exp_name=20260916_101500.123456_np_loc_Unet_mit_b2_1024_s42
```

Any config value can be overridden on the command line:

```bash
python train.py model.lr=0.0002 model.max_epochs=30 data.batch_size_train=4
python train.py data=neophytes_split_cv3_train_1024 model=model_neophytes_mit_b2_ndsm
```

Running the SAGRNet model. All the parameters for the data, learning rates etc. are the same like in the base model 
```bash
## Simply just running the base model
python train_graph_hydra.py model=sagrnet

## Running it with extra parameters: height and phenology state
python train_graph_hydra.py model.max_epochs=5 model=sagrnet_ndsm  model.in_channels.ndsm=1 data=neophytes_split_cv3_train_1024 model.plot_predictions=True model.graph_config.use_phenology=True

```

---

## 4. Faster experiments fitting on a small GPU

The default (training on original resolution with 1024 crops during training) is expensive, and with a MiT encoder, it does not fit on a consumer GPU.
Two different ways to speed things up:

**(a) Smaller crops, same resolution**. The crop window is
~512 px of the original tile and is fed to the network at 512 px, so plants keep
their size in pixels and only the context shrinks (cheap and low-risk)

```bash
python train.py data=neophytes_split_cv3_train_512
python test.py exp_name=<run>   # auto-selects neophytes_split_cv3_test
```

```bash
python train_graph_hydra.py model.lr=0.0002 model.max_epochs=5 data.batch_size_train=32 data.batch_size_test=16 data.batch_size_val=16 data.num_workers=16 model=sagrnet_ndsm  model.in_channels.ndsm=1 model.graph_config.graph_kdtree_radius=0 data=neophytes_split_cv3_train_512 model.plot_predictions=True model.graph_config.use_phenology=True
```


**(b) Half resolution**. A ~1024 px window is downsampled by a factor of 2 (ds2) down to a 512 px
crop, so the model sees the same ground area as the default config with a quarter
of the pixels, at roughly 4.6 mm/px instead of 2.3 mm/px. Small neophytes lose the most accuracy.

```bash
python train.py data=neophytes_split_cv3_train_512_ds2
python test.py exp_name=<run>   # auto-selects neophytes_split_cv3_test_ds2
```

Resolution is the one setting that should match between training and testing: a model trained on half-resolution crops has to be evaluated on half-resolution tiles, or every plant appears twice as large as anything it saw during training.
For the `_ds2` runs, scores are computed on a 1024 px label grid so very thin structures shrink or vanish: comparable *between* half-resolution runs, but report final numbers at full resolution.

Crop size, in contrast, does **not** necessarily have to match. 
Many encoders (e.g. ResNets, MiT/SegFormer) are resolution-agnostic: ResNets are fully convolutional, and MiT/SegFormer deliberately has no positional embedding, so a model trained on 512 px crops runs on a whole 2048 px tile unchanged. 
No test-time tiling is needed, which is why `patch_2_img_size` stays `False`. 
It is implemented for e.g. ViT-based architectures, where a fixed patch grid does tie the model to one input size.

> If a run still does not fit: lower `data.batch_size_train` and `data.batch_size_val` , and/or use a smaller model.

---

## 5. Main metric: F1 in cross-validation

The interesting question is not how well a model does on tiles from orthophotos it has already seen, but whether it recognises a species **at a site it has never seen**.

The five folds in `cv_folds` (`configs/data/neophytes_names_colors.yaml`) each hold out four sites; every site is held out exactly once. 
Train five models, evaluate each on its own held-out sites, and report the **mean ± std of the F1 score over the folds, overall and per class**.
Use `python evaluate_cv.py` to calculate mean ± std across cv folds.
It is the main metric of this project, and the one to compare methods on.

> Important: Report always the per-class F1 as well as the mean. The background class should be excluded from the calculation of the F1 average to better compare with methods, that do not use an additional background class.

### Iterating on a single fold

Five full trainings per idea is a lot. For day-to-day experiments, run **`cv3`** (its score usually sits closest to the five-fold mean)
and only do the full five-fold sweep once a method looks promising.

---

## 6. Repo structure

```
train.py             training loop; builds datamodule + model, fits, runs a test pass
test.py              loads a checkpoint, computes all metrics and the qualitative figures
inference.py         applies a model to whole orthophotos, writes georeferenced GeoTiffs
evaluate_cv.py       aggregates the five CV folds
dataset_stats.py     builds stats_imagewise.csv from the dataset

datasets/
  neophyte_dataset.py     reads tiles + labels (+ elevation), class mapping, sample weights,
                          few-shot selection, optional RAM preloading
  neophyte_datamodule.py  train/val/test/pick dataloaders, weighted sampler
models/
  semseg_plm.py           LightningModule around an SMP model, elevation fusion, metrics
utils/
  transform_utils.py      builds the albumentations pipeline from the config
  crop_transforms.py      TargetedRandomResizedCrop: crops anchored on foreground
  callback_utils.py       builds the Lightning callbacks from the config
  scheduler_utils.py      LR schedulers from the config
  eval_utils.py           confusion-matrix metrics, breakdowns, plots, prediction figures
  utils.py                small path/dict helpers
configs/
  train.yaml test.yaml inference.yaml       top-level configs
  data/    splits, class definitions, transforms, sampling
  model/   architectures, inputs, loss, schedule
```

---

## 7. Configuration with Hydra

`python train.py` reads exactly one file, `configs/train.yaml`. That file holds the run-level settings (experiment name, seed, logger, paths) and a `defaults` list naming one data config and one model config. Each of those is in turn only a `defaults` list, so the full config is assembled from seven files:

```
python train.py
└── configs/train.yaml                       exp_name, seed, logger, log paths
    ├── data: neophytes_split_cv3_train_1024.yaml    fold-specific overrides
    │   ├── data.yaml                        sampling, batch sizes, value_mapping, few-shot
    │   ├── neophytes_names_colors.yaml      class names, colours, display order, CV folds
    │   ├── split_cv3.yaml                   which site folders are train / val / test
    │   └── transforms_1024.yaml             crop size, augmentations, normalization
    └── model: model_neophytes_mit_b2.yaml   encoder override
        └── model.yaml                       architecture, inputs, loss, schedule, callbacks
```

Everything a file pulls in lands under `data.*` or `model.*`, which is why overrides read like `data.batch_size_train=4` and `model.lr=0.0002`. 
Later entries in a `defaults` list win over earlier ones, a file's own keys win over everything it pulls in, and the command line wins over all of it. 
`test.yaml` and `inference.yaml` are built the same way.

Swapping one line of a `defaults` list is therefore a whole experiment: the five CV folds differ only in their `split_cv<n>` entry, and the half-resolution configs of section 4 only in their `transforms_` entry. A new experiment often means writing a little new config file, not touching code.

### Things worth knowing about the defaults:

- **Class imbalance.** `weighted_sampling: inverse_image` draws a tile with a
  probability derived from how rare its rarest class is, counted per image rather
  than per pixel, so one huge blob does not outvote a hundred small plants.
  `bg_fraction` caps how much of an epoch is background-only tiles, and
  `cap_quantile` / `lift_quantile` keep the rarest class from being drawn in
  nearly every batch. The loss (`Focal`) attacks the same problem from the other
  side. Pushes senecio, which appears in many images but doesn't have much label area
- **Targeted crops.** `TargetedRandomResizedCrop` anchors the training crop on a
  foreground pixel with probability `targeted_prob`.
- **Few-shot subsets.** `few_shot_k` restricts training to k images per class, for
  experiments on how much labelled data is really needed. The default
  `few_shot_mode: max_px_site_pheno` spreads those k images over sites and
  phenological phases; `few_shot_bg_k` controls how many background-only tiles come
  on top. See `configs/data/data.yaml` and `select_few_shot_for_class` in
  `datasets/neophyte_dataset.py` for the other selection modes.
- **Validation.** `val_few_shot_k: null` validates on the complete val set,
  including background-only tiles. Filtering them away makes validation fast but
  hides false positives on empty ground.

---

## SAGRNet

The SAGRNet is the the implementation of the paper `SAGRNet: A novel object-based graph convolutional neural network for diverse vegetation cover classification in remotely-sensed imagery` by Gui et al. [https://doi.org/10.1016/j.isprsjprs.2025.06.004](https://doi.org/10.1016/j.isprsjprs.2025.06.004). In summary it leverages a graph structure of super-pixels/segments to detect neophytes. 


Changes in comparison to the original implementation (original repository from the authors [https://github.com/baoling123/GCN-remote-sensing-classification](https://github.com/baoling123/GCN-remote-sensing-classification) )

- Changed the input features per node:
  - RGB mean, std and covariance eigenvalues -> adapted from the original code
  - Log of the area -> adapted from the original code
  - aspect ration -> from the original code
  - eccentricity -> ours
  - DSM/DTM/nDSM (Elevation) mean, std and valid fraction -> ours
  - phenology one-hot encoded -> ours
- Graph construction - how the edges between the segments are build
  - KDTree -> adapted from the original code
  - Neighboring nodes -> ours
- Model prediction with label propagation and smoothing


The following parameters have been added specifically for this implementation:

| Parameter | sagrnet | sagrnet_ndsm | Description |
| --- | --- | --- | --- |
| in_channels.image | — (base) | 3 | RGB input |
| in_channels.ndsm | — | 1 | loads the nDSM raster: +3 node features (mean, std, valid fraction) |
| graph_data.graph_cache_dir | ./tmp | ./tmp | unused — the script reads data.graph_cache_dir (./graph_cache from data.yaml) instead |
| graph_config.use_phenology | True | True | adds a 3-dim phenology one-hot per node |
| graph_config.felzenszwalb.felz_scale | 100 | 100 | Felzenszwalb scale (higher = larger segments) |
| graph_config.felzenszwalb.felz_sigma | 0.4 | 0.4 | Gaussian smoothing before segmentation |
| graph_config.felzenszwalb.felz_min_size | 30 | 30 | minimum segment size [px] |
| graph_config.graph_kdtree_radius | 0 | 0 | edge construction: 0 = pixel-boundary adjacency graph is constructed, >0 = connect segments whose centroids lie within this radius [px] |
| graph_config.use_prediction_node_label_propagation | True | True | CorrectAndSmooth smoothing of predictions at val/test |
| graph_config.prediction_node_label_propagation_args.iters | 2 | 2 | number of smoothing iterations |
| graph_config.prediction_node_label_propagation_args.alpha | 0.5 | 0.5 | neighbor weight in smoothing (1 = copy neighbor mean) |
| plot_predictions | False | False | save qualitative figures after training |
| plot_num_tiles | 4 | 4 | number of tiles drawn |
| plot_max_size | 1024 | 1024 | downscale limit for the figure panels [px] |


To accommodate the parameters, you will need to run the `train_graph_hydra.py` training script in comparison to the  other baseline models. The rest stays the same.

Running the baseline:
```bash
python train_graph_hydra.py model.lr=0.0002 model.max_epochs=50 data.batch_size_train=32 data.batch_size_test=16 data.batch_size_val=16 data.num_workers=16 model=sagrnet_ndsm  model.in_channels.ndsm=1 model.graph_config.graph_kdtree_radius=0 data=neophytes_split_cv3_train_512 model.plot_predictions=True model.graph_config.use_phenology=True
```

## SAM3 ensemble evaluation

Run the trained binary prompt-conditioned ensemble on all six species per tile:

```bash
python evalSam3.py \
  --checkpoint checkpoints/sam3/sam3_checkpoint_best.pth \
  --device cuda \
  --threshold 0.5 \
  --output-dir outputs/sam3_eval
```

Add `--hf-login` for the hidden token prompt if needed. Specify dataset folders
with `--test-dirs /data/site/test ...`, or use `--paths-file subset_paths.yaml`
with an `image_dir.test` list. Without either, the script tries the downloaded
subset paths and then `configs/data/split_local.yaml`. Relative paths use the
repository directory. Use the same split convention as the training experiment;
a checkpoint does not establish that a proposed test folder was held out.

Image size, height scaling limit, SAM backbone identifier, and proposal count
are taken from the checkpoint's configuration unless explicitly overridden.
Evaluation reuses the training script's deterministic RGB/nDSM preprocessing.
It never calls the model's ground-truth-dependent `prepare_inputs` method.

For each species, scores are `softmax(binary_logits)[:, 1]`. The combined map
selects the species with the largest score at each pixel. If that winning score
is below `--threshold` (default 0.5), the pixel gets ID 0 (nothing); otherwise it
gets species ID 1–6. Ties select the lowest species ID. Setting the threshold to
0 disables rejection. These are independently learned binary probabilities,
not a joint calibrated six-class distribution or SAM proposal scores. Select
any alternative threshold on validation data (`--split val`), then keep it
fixed for test evaluation.

Prompts run sequentially, with gradients disabled, so the GPU batch is not
expanded sixfold. `--max-batches 1 --no-save-maps` provides a short smoke run.
A smoke run reports metrics for only the processed subset.

Outputs:

- `metrics.json`: per-species and macro precision, recall, IoU, F1, confusion
  matrix (rows=true, columns=predicted), evaluated tile count, and settings.
- `per_species.csv`: the six species' metrics and TP/FP/FN pixel counts.
- `maps/000000_labels.png`: combined IDs 0–6 for each tile.
- `maps/000000_confidence.pt`: winning foreground probabilities, including on
  rejected pixels, saved as a CPU tensor.
- `maps/000000_color.png`: color previews for the first `--save-previews` tiles
  (default 10); black means nothing.
- `manifest.json`: the mapping from numeric output IDs to source image paths.

`--no-save-maps` writes metrics only. Background is excluded from macro means,
but species predictions on background count as false positives. Values -1,
254, and 255 are excluded from metrics; their predicted map pixels are still
saved. Undefined ratios are JSON null / blank CSV cells and excluded from the
corresponding macro mean; the JSON records how many species contributed.
All metrics and output maps use the resized input grid (normally 1008 × 1008),
not the original tile resolution. PNGs have no geographic metadata.

### W&B logging for SAM3 training

Training logs to W&B online by default; no logging flag is needed:

```bash
wandb login
python trainSam3.py --wandb-project sam3-neophytes --wandb-name experiment-1
```

Append your usual data, device, and Hugging Face options. Use `--wandb-entity`
for a specific username/team. Authentication uses your existing W&B login or
`WANDB_API_KEY`; the script does not put API keys in its logged configuration
or checkpoints. `wandb` is already listed in `environment.yml`.

For a compute node without internet:

```bash
python trainSam3.py --wandb-mode offline
```

Local W&B files are stored under the chosen checkpoint output directory.
They can be uploaded later using `wandb sync <offline-run-directory>`.
Online syncing is the default even if `WANDB_MODE` was previously set.
Use `--wandb-mode offline` explicitly for local-only recording.

Each completed epoch logs `train/loss`, `val/loss`, `train/learning_rate`,
`val/best_loss`, and `time/epoch_seconds`. Run configuration includes CLI
settings, resolved dataset folders, split sizes, and trainable parameter count.
The best validation loss and its epoch are also recorded in the run summary.
The run closes on normal completion or a training exception. Model weights
continue to be saved locally; this integration does not upload checkpoints or
add model/gradient watching. The old `--wandb` flag is accepted for compatibility
but no longer needed. W&B startup information is quieted; actual errors and
warnings remain visible. `train.py` already defaults to W&B via its config and
now uses the same quiet settings with online syncing. Its explicit `logger=csv`
override remains available.
`--check-data` does not start a W&B run.

W&B starts before pretrained model loading, and the terminal prints the effective
mode, local log directory, and online run URL. Training prints stage transitions
and batch losses with flushed output. Batch loss is logged from the first batch,
then every `--wandb-log-every` batches (default 10); use 1 to log every batch.
Batch and epoch charts have separate step axes. Epoch aggregate metrics still
appear only after training and validation complete.


# AI usage
In this chapter, we disclose where and for what purpose we used generative AI for working on this project.

## SAGRNet

We used a generative AI coding assistant (Mistral Vibe) to port SAGRNet to this repository. 

| Path | How generative AI was used | How it was checked |
|:-----|:---------------------------|:-------------------|
| `models/sagr.py` | Troubleshooting with porting to a pl.LightningModule and all the evaluation metrics from the baseline models. | Manually reviewed the differences from the baseline models and validated while training and evaluation. |
| `datasets/graph_data.py` | Help in adapting the existing dataset/datamodule to graph format. Supported in: adding node-feature extraction, node labels, adjacency edge construction and graph caching. | Manual inspection of each of the changes and checked if they were valid. Additionally, checked with the implementation of the original paper. Validated that all configuration are passed correctly. |
| `utils/graph_plot_utils.py` | Generated the whole function for qualitative purposes. Gave as example, already created code for such plots which I have created at the beginning of the project. | Checked the output. This script is not really critical so no rigorous checking was done. |
| `test_graph.py` | Took the base test.py script and let the AI help me extending to a pixel by pixel evalation. | Validated the output. |

## PlantNet + SegFormer Experiments

We used a generative AI coding assistant (OpenAI Codex) to support
the implementation and evaluation of the PlantNet and SegFormer experiments.

| Path | How generative AI was used | How it was checked |
| --- | --- | --- |
| `scripts/` and `experiments/plantnet_*/` | Assisted with implementing and fine-tuning single-label and multi-label classifiers. | Checked the training settings, class definitions and data splits. Compared evaluation results across the five folds. |
| `experiments/simdinov2_seghead/` | Helped explore pixel segmentation and ways to combine classification with segmentation. | Compared predicted masks with annotations and reviewed results across folds. |
| `experiments/segformer/` | Suggested exploring larger context windows, alternative loss functions and class-aware sampling. | Reviewed the configurations and compared segmentation predictions and results across folds and species. |

