# drone-synth-data

Blender-based synthetic thermal (LWIR-look) drone images, tested honestly on real thermal video.

This is a **closed research experiment** (frozen November 2026), not a product. The question it answers:

> For a small detector (YOLOv8n, COCO-pretrained), does pretraining on this synthetic data help when you only have 100–200 real thermal images?

**Short answer: real data does almost all the work.** 100 real images take the model from 0.18 to 0.71 mAP50. Adding synthetic pretraining on top gives a small, session-dependent difference.

---

## Results

Test set: Svanström drone detection dataset, IR videos, 2724 frames (1151 drone + 1573 bird / airplane / helicopter), split by **recording session** (3 sessions in test, 3 other sessions in the fine-tune pool, no session overlap). imgsz 640. Mean over 3 seeds, [min–max].

| Arm | Real images (N) | mAP50 | mAP50-95 | Recall | False alarm @0.25 |
|---|---|---|---|---|---|
| Synthetic only (control) | 0 | 0.183 [0.164–0.195] | 0.057 | 0.344 | 76.0% |
| Synthetic only (with hot distractors) | 0 | 0.134 [0.118–0.164] | 0.042 | 0.232 | 55.1% |
| Real only (COCO start) | 100 | 0.711 [0.689–0.723] | 0.281 | 0.711 | 10.4% |
| Synthetic pretrain + real | 100 | 0.724 [0.706–0.735] | 0.300 | 0.768 | 12.3% |
| Synthetic (distractors) pretrain + real | 100 | 0.745 [0.736–0.758] | 0.308 | 0.784 | 10.2% |
| Real only (COCO start) | 200 | 0.602 [0.314–0.749] | 0.256 | 0.681 | 6.6% |
| Synthetic pretrain + real | 200 | 0.713 [0.658–0.756] | 0.299 | 0.778 | 10.7% |
| Synthetic (distractors) pretrain + real | 200 | 0.729 [0.707–0.751] | 0.302 | 0.770 | 9.9% |

N = drone + negative frames (half each). False alarm = share of negative frames with at least one "drone" box at confidence ≥ 0.25.

**Paired difference vs. real-only (same N, same seed; seeds 42 / 1 / 2), mAP50**

| Comparison | Per seed | Mean |
|---|---|---|
| N=100, synthetic pretrain | +0.044 / +0.012 / −0.017 | +0.013 |
| N=100, synthetic (distractors) pretrain | +0.054 / +0.035 / +0.013 | +0.034 |
| N=200, synthetic pretrain | +0.344 / −0.016 / +0.007 | +0.111 (misleading, see below) |
| N=200, synthetic (distractors) pretrain | +0.393 / −0.014 / +0.002 | +0.127 (misleading, see below) |

**Per test session, mAP50 (drone frames only)**

| Arm | N | Session 81 | Session 83 | Session 85 |
|---|---|---|---|---|
| Real only | 100 | 0.802 | 0.811 | 0.863 |
| Synthetic pretrain + real | 100 | 0.813 | 0.803 | 0.858 |
| Real only | 200 | 0.600 [0.280–0.773] | 0.849 | 0.884 |
| Synthetic pretrain + real | 200 | 0.808 | 0.812 | 0.878 |

### What this shows

1. **Real data dominates.** Synthetic-only 0.18 → 100 real images 0.71; false alarms 76% → ~10%.
2. **Synthetic pretraining adds little on average.** Only one of four comparisons is consistent across all 3 seeds (distractor pretrain at N=100, +0.034). With four comparisons, that is weak evidence.
3. **The large N=200 "gain" comes from one collapse.** One real-only run (seed 42) dropped to 0.28 on test session 81 while its training-time validation curve ended normally. Excluding it, the N=200 difference is about zero. None of the 12 synthetic-pretrained runs collapsed. One event: an observation, not a claim.
4. **The effect depends on the session.** Synthetic pretraining helps on session 81, slightly hurts on session 83, neutral on 85.
5. **Synthetic-only models are poor here** because the rendered scenes do not look like the real ones (real frames have tree lines, buildings and textured ground near the horizon; renders are mostly open sky or flat ground).

### Limitations

- 3 seeds, 3 test sessions (one with only 55 drone frames). No statistical significance is claimed.
- **Training budgets differ:** pretrained arms saw synthetic pretraining plus 100 fine-tune epochs; real-only saw 100 epochs. This compares workflows; it does not prove the difference comes only from the synthetic data.
- One model (YOLOv8n), one real dataset and camera (FLIR Boson 320), one recipe; final-epoch weights, no checkpoint selection.
- The thermal renderer imitates the look of LWIR images; it is not a physical thermal simulation.
- Fine-tune sessions are unbalanced (it follows how many videos each session has).

### Not claimed

- That synthetic data "adds X points".
- That synthetic pretraining makes training more stable.
- Generalisation to other cameras, scenes or ranges.
- Number-to-number comparison with other papers (different models, test sets, N definitions).
- Any on-device performance, or fitness for operational use.

Related work: Liiv et al., arXiv:2608.17799 (2026) ran a similar synthetic-pretrain vs. real-only study with larger detectors; our direction of finding is consistent with theirs.

---

## Method notes

### Earlier test set: leakage audit

Before moving to the Svanström data, I evaluated on an earlier public drone test set. `scripts/audit_leakage.py` computes a perceptual hash (dHash) for every image and compares test images with training images:

- 1,149 of 1,298 test images (88.5%) had a near-identical image in the training split (Hamming distance ≤ 5); 248 were identical.
- 74% of the test set fell into groups of similar frames (Hamming distance ≤ 10); the largest group had 198 frames.

I retired that test set. No number in this README comes from it. This is a property of how video frames end up in random splits, not a criticism of the dataset authors.

### Rendering bug: the drone was in the ground

For months the scene generator never read the altitude setting, so in the renders the drone sat in the ground instead of in the air. The config looked right; the images were not. Lesson: inspect generated samples (`scripts/preview_labels.py`), not only the config.

## Recipe

- Synthetic data: Blender 5.1.2, 5 drone models, Poly Haven HDRIs, ground-to-air camera, optional hot distractors (`distractors.py`), YOLO labels written automatically.
- Synthetic-only training: YOLOv8n from `yolov8n.pt`, 50 epochs, imgsz 640, batch 16.
- Fine-tune: 100 epochs, early stopping off, final epoch used, AdamW (Ultralytics auto), no layer freezing. Pretrained weights are seed-matched.
- Real images: chosen from the fine-tune pool with a fixed seed, spread across as many videos as possible (`secim_abc.py`). A separate 60-frame monitor set (15 other videos) is used only to watch curves.
- Ultralytics 8.4.14, Python 3.10, single RTX 4070 Laptop GPU. One fine-tune run + evaluation ≈ 8–10 minutes.

## Main scripts

| Script | Purpose |
|---|---|
| `scripts/generate_scene.py` | Blender scene generator (RGB + thermal look, labels) |
| `scripts/distractors.py` | Hot distractor objects for thermal scenes |
| `scripts/augment_images.py` | Augmentation and optional thermal sensor model |
| `scripts/preview_labels.py` | Visual label check |
| `scripts/build_svanstrom_ir.py` | Converts Svanström IR videos to YOLO, session-level split |
| `scripts/audit_leakage.py` | Near-duplicate (dhash) leakage audit |
| `scripts/measure_ir.py` | Image statistics for real vs. rendered frames |
| `scripts/train_yolo.py` | Training (multi-source, seeds, start weights, fine-tune options) |
| `scripts/eval_thermal_baseline.py` | Evaluation on the frozen test split |
| `scripts/secim_abc.py`, `run_abc.py`, `ek_analiz_abc.py` | The A/B/C experiment: selection, 18 runs, summary, per-session and multi-threshold analysis |

Other files in `scripts/` and the root are earlier helpers kept for history; their paths are relative to the repo root. Code comments are mostly in Turkish.

Not included: 3D models, HDRIs, rendered images, real data, trained weights.

## Data and asset credits

- **Svanström et al.**, drone detection dataset (IR, visible, audio), CC0. Svanström, Alonso-Fernandez, Englund, *A dataset for multi-sensor drone detection*, Data in Brief, 2021. Zenodo: 10.5281/zenodo.5500576. GitHub: DroneDetectionThesis/Drone-detection-dataset.
- **Poly Haven** HDRIs, CC0.
- **Sketchfab drone models** (used for rendering, not distributed here), CC Attribution:
  - "Quadcopter drone" by Annelida — https://sketchfab.com/3d-models/quadcopter-drone-ca8f0f70a1014e77a6777dc248e9bf5a (this file appeared in an early commit of this repository's history)
  - "Dji fpv combo" by lewis.z — https://sketchfab.com/models/7fcc4bad7b5a4f298f7677522312360f
  - "DJI Mavic 3" by llirikslon — https://sketchfab.com/models/c5a5abae1dea468ab73b1bdc7d616fa6
  - "Dji phantom 4" by dimazzis — https://sketchfab.com/models/a24ca9c170874ca1a81da2de21e7945c
  - "FPV Racing Drone" by jbabs — https://sketchfab.com/models/22f2ba667d6a4b7eaebd05539cb9ffb9
  - License for all five: CC Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: rendered in Blender with a thermal-look material; the models themselves are not redistributed.

DJI and product names are trademarks of their owners. This project is not affiliated with or endorsed by DJI or any manufacturer.

## License

Code: **AGPL-3.0** (see `LICENSE`). This project uses Ultralytics YOLO, which is distributed under AGPL-3.0.

Author: NPLABs — X: @aksekili_ai
