# Token Pruning for Vision Transformer FC1 Hardware Co-design

This team project studies whether pruning Vision Transformer patch tokens reduces FC1 latency after the accelerator already reuses activations, prefetches weights, and overlaps output stores. It pairs a DeiT-Tiny accuracy experiment on Imagenette with a Python scheduling model for a 16 × 16 W8A8 systolic array.

## The experiment

- Score patch tokens by activation magnitude before the fifth transformer block. Keep the class token and preserve the original order of the retained patches.
- Compare magnitude selection with random pruning at the same retention ratio. The notebook also evaluates mixed-precision FC1 using fake quantization.
- Model a 32-row activation panel, ping-pong weight and output buffers, and a shared memory port. Include the cost of token scoring, selection, compaction, and activation conversion.

![Serialized and overlapped FC1 architectures](figure/fig_3_3_baseline_proposed.svg)

## Results

| Configuration | Imagenette accuracy | Estimated cycles for 12 FC1 layers |
| --- | ---: | ---: |
| Serialized, all tokens | 74.859% | 2,934,864 |
| Prefetch and output overlap, all tokens | 74.859% | 1,712,016 |
| Prefetch and output overlap, 75% of patch tokens retained | 74.689% | 1,501,580 |
| Prefetch and output overlap, 50% of patch tokens retained | 71.299% | 1,224,124 |

The 75% magnitude policy traded **0.170 percentage points** of accuracy for **12.3% fewer modeled cycles** versus the same overlapped schedule with all tokens. Random pruning at 75% averaged 72.618% across three seeds. Accuracy values come from the archived independent evaluation split. The hardware figures are Python schedule estimates at **16 bytes per cycle** and include one selector invocation for pruned cases. RTL, synthesis, and board measurements were planned as later work.

## Reproduce

The scheduling model and tests use only Python's standard library:

```sh
python fc1_cycle_model.py --bandwidth 16 --keep 0.75 --schedule combined
python -m unittest discover -s tests -v
```

For the accuracy experiments, install a matching PyTorch and Torchvision pair for your device, then install the notebook dependencies and run the notebook cells in order. The notebook downloads public Imagenette data and pretrained DeiT-Tiny weights. A GPU is recommended for the full evaluations and sweeps.

```sh
python -m pip install -r requirements.txt
jupyter lab Codesign_Proposal.ipynb
```

The archived run used PyTorch 2.11.0, Torchvision 0.26.0, and timm 1.0.30. The notebook writes metrics under `build/vit_results/`.

## Project material

- [Full experiment notebook](Codesign_Proposal.ipynb)
- [Original technical proposal and project plan](README_ViT_Proposal.md)
- [Shared memory and control paths](figure/fig_3_4_memory_control.svg)

Academic team project, published with the team's permission. The notebook keeps the team's experiment code, and its saved outputs and environment-specific paths have been cleared for this release.
