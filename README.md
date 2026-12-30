# DP-ST-GCN for interaction-aware skeleton-based action recognition

Companion guide for PeerJ manuscript 151964, “Interaction-Aware Skeleton-Based Action Recognition Using a Dual-Person Spatial-Temporal Graph Convolutional Network” by Weiguo Lai and colleagues.

## Description

The model assigns one of 51 action labels to an annotated clip. It represents two people as a single graph of 50 joints with nine cross-person edges. The comparison model processes each person separately and combines the predictions. This workflow assumes known action boundaries.

## Code information

Use [Zenodo v1.0.0](https://doi.org/10.5281/zenodo.23879322) or the [matching GitHub tag](https://github.com/Research-Group-Ai/DP_ST_GCN_Python/tree/v1.0.0). Extract the ZIP and open a terminal in the directory containing train.py. The commands below target this specific release.

| File | Role |
| --- | --- |
| dataset.py and features.py | Read a CSV manifest, load clips, sample frames, normalize coordinates and construct feature streams |
| graph.py and model.py | Define graph connections, the dual-person model and the independent baseline |
| train.py | Fit one stream and save the best validation checkpoint and epoch history |
| evaluate.py | Generate class probabilities, predictions, labels, attention and a confusion matrix |
| fusion.py | Select a joint-stream weight using paired validation predictions |
| partial_observation.py and benchmark.py | Support partial-clip and computational efficiency analyses |
| plots.py, plot_all_figures.py and plot_architecture.py | Provide plotting utilities |

## Requirements and setup

The archive lists NumPy >=1.24, PyTorch >=2.2, scikit-learn >=1.3 and Matplotlib >=3.7. The following example uses Python 3.10 on Linux and a newer PyTorch version for the torch.amp.GradScaler interface. Run these commands from the extracted source directory.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==1.26.4" "torch==2.4.1" -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.amp.GradScaler)"
python train.py --help
python -m pip freeze > environment.txt
```

Training selects CUDA when available and otherwise uses the CPU. The paper reports Ubuntu 22.04, an RTX 3090 with 24 GB VRAM, 32 GB RAM, CUDA 11.8 and cuDNN 8.7. See the version differences below.

## Dataset information and preparation

Use the [PKU-MMD project resources](https://github.com/STRUCT002/PKUMMD/blob/master/index.html) to obtain skeleton sequences, action annotations and the corresponding cross-subject partition. Record the phase and file versions. The Python loader expects prepared clips, not continuous recordings. The study-specific manifest is not included in this guide.

1. Match each recording to its annotations. Assign recordings to train or val according to the study's cross-subject partition before cutting clips. Verify that the subject sets are disjoint. Keep an audit table of recording ID, subject, frame bounds, action ID and split.
2. Extract each labeled interval according to the annotation file's frame numbering and end-point convention. Preserve tracking order. Store XYZ coordinates in an array of shape (T, 2, 25, 3) with T positive. Zero-fill absent people. Do not flatten the person and joint axes before loading.
3. Map the 51 classes consistently to integers 0 through 50. Subtract one only for source labels numbered 1 through 51. Exclude background intervals. Save one array per interval as .npy or .npz with the key skeleton.
4. Create manifest.csv in the source directory. Resolve clip paths relative to this CSV. These example rows illustrate the format. Replace them with the full partition.

```csv
path,label,split
clips/a001.npy,0,train
clips/b002.npz,12,val
```

For example, given a prepared NumPy array named clip, use the following Python statements to save the first example file.

```python
from pathlib import Path
import numpy as np
Path("clips").mkdir(exist_ok=True)
np.save("clips/a001.npy", np.asarray(clip, dtype=np.float32))
```

## Usage instructions

Check the manifest and load one example per split before training.

```bash
python - <<'PY'
from dataset import SkeletonDataset
import torch
for split in ("train", "val"):
    ds = SkeletonDataset("manifest.csv", split, "joint")
    x, y = ds[0]
    assert 0 <= y < 51 and torch.isfinite(x).all()
    print(split, len(ds), tuple(x.shape), y)
PY
```

Train and evaluate the joint and bone streams separately. Keep the manifest unchanged so the prediction rows correspond to identical clips.

```bash
set -e
for stream in joint bone
do
  python train.py --manifest manifest.csv --stream "$stream" --epochs 80 --batch 64 --seed 42 --output "$stream.pt"
  python evaluate.py --manifest manifest.csv --checkpoint "$stream.pt" --split val --output "$stream.npz"
done
python fusion.py --joint joint.npz --bone bone.npz --output fused.npz
python train.py --manifest manifest.csv --stream joint --baseline --output baseline.pt
python evaluate.py --manifest manifest.csv --checkpoint baseline.pt --split val --output baseline.npz
```

For motion experiments repeat the loop with joint_motion and bone_motion. Preserve the .pt.history.json files. Compare the joint model with baseline.npz separately from the fused result. Check the selected weight and accuracy with the following command.

```bash
python - <<'PY'
import numpy as np
with np.load("fused.npz") as f:
    assert f["probs"].shape == (len(f["labels"]), 51)
    print("Joint weight", float(f["joint_weight"]))
    print("Validation accuracy (%)", 100 * (f["pred"] == f["labels"]).mean())
PY
```

## Methodology and interpretation

The paper samples 100 frames per clip, centers both people on the first person's spine base and scales coordinates using that person's spine-to-neck distance. Bone features are child minus parent coordinates. Training uses Adam with learning rate 0.001, weight decay 0.0005, cosine annealing, inverse-square-root class weights, label smoothing of 0.1 and early stopping after 12 epochs without improvement. Validation disables random augmentation.

The fusion script tests joint weights from 0 to 1 in steps of 0.01, retaining the first maximum. The bone weight is one minus the joint weight. The manuscript reports 90.70% fused validation accuracy. This is a validation-tuned result, not an independent test estimate or a guaranteed output.

### Version differences affecting replication

| Setting | Manuscript | Archived v1.0.0 |
| --- | --- | --- |
| PyTorch | 2.1.0 | requirements.txt specifies >=2.2 |
| Gaussian jitter | SD 0.01 on valid joints | SD 0.005 added to the full array |
| Temporal masking | Five frames | Random width of 1–9 frames for 100-frame clips |

The example commands use release defaults. The original split manifest, run configuration and training logs are needed to resolve these differences and establish exact numerical agreement. The guide does not certify an independent rerun.

## Citations

- Lai W, Li J, Gao X, Lai P, Zhao C, Feng H. Interaction-Aware Skeleton-Based Action Recognition Using a Dual-Person Spatial-Temporal Graph Convolutional Network. PeerJ manuscript 151964.
- Research Group (2026). DP-ST-GCN v1.0.0. Zenodo. https://doi.org/10.5281/zenodo.23879322
- Liu C, Hu Y, Li Y, Song S, Liu J (2017). PKU-MMD: A Large Scale Benchmark for Continuous Multi-Modal Human Action Understanding. https://arxiv.org/abs/1703.07475

## License and contribution guidelines

Zenodo lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for this release. Credit the creators, link the license and identify changes. PKU-MMD is separately distributed under its provider's terms. Report problems through [GitHub Issues](https://github.com/Research-Group-Ai/DP_ST_GCN_Python/issues) with the release tag, environment, command and error message. For proposed changes, include a minimal test and describe any effect on preprocessing or evaluation. Avoid attaching restricted participant data.
