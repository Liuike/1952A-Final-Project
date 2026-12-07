# CS1952A Final Project — Visual Preference Transfer for Unsupervised Skill Discovery

**Steering State-Normalized METRA with 8 Source Videos, Frozen DINOv2 & Auto-Scaled Rewards**

All project code, documentation, presentations, figures, rollout videos, source clips, and verified evaluation artifacts are organized under a single self-contained directory: [`visual_preference_transfer/`](visual_preference_transfer/).

---

## Research Poster Preview

![CS1952A Research Poster](visual_preference_transfer/presentation/CS1952A_Visual_Preference_Transfer_Poster.png)

### Presentations & Poster Deliverables
- **48×36 Research Poster:** [PDF (Print-Ready)](visual_preference_transfer/presentation/CS1952A_Visual_Preference_Transfer_Poster.pdf) · [PPTX (Editable)](visual_preference_transfer/presentation/CS1952A_Visual_Preference_Transfer_Poster.pptx) · [PNG (2400×1800)](visual_preference_transfer/presentation/CS1952A_Visual_Preference_Transfer_Poster.png)
- **3-Minute Pitch Deck (6 Slides + Timed Speaker Notes):** [CS1952A_Visual_Preference_Transfer_3min.pptx](visual_preference_transfer/presentation/CS1952A_Visual_Preference_Transfer_3min.pptx)
- **Full Technical Slide Deck (12 Slides):** [CS1952A_Visual_Preference_Transfer_Slides.pptx](visual_preference_transfer/presentation/CS1952A_Visual_Preference_Transfer_Slides.pptx)

---

## Key Results (Matched 2M-Step State-Normalized METRA, 3 Seeds / Arm)

Using a frozen posture-gated **DINOv2 v2** visual preference scorer fitted on just **8 video clips of one nominal tan quadruped** (4 upright walk `"Do"`, 4 random `"Don't"`; **no target preference labels used to fit the scorer**) and one shared dimensionless target std ratio ($\rho = 0.25$) with detached additive SAC shaping $r_{\text{SAC}} = \mathrm{sg}(r_M + \lambda_{\text{eff}} s_t)$:

| Robot & Method (mean ± across-seed SD, $n=3$) | Primary Score\* | Final-Half Upright | Net Disp. (m) | Endpoint Spread (m) | Native DMC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Nominal Quad — Vanilla METRA | `0.285 ± 0.075` | `24.0% ± 12.2%` | `6.02 ± 1.93` | `8.37 ± 2.56` | `0.202` |
| **Nominal Quad — DINOv2 v2 ($\rho=0.25$)** | **`0.681 ± 0.031 (+139%)`** | **`87.0% ± 4.5%`** | **`13.08 ± 1.56`** | **`16.61 ± 2.17`** | **`0.472`** |
| Unseen Red Quad — Vanilla METRA | `0.315 ± 0.052` | `13.1% ± 7.1%` | `7.66 ± 0.96` | `9.85 ± 0.99` | `0.226` |
| Unseen Red Quad — FrameDiff ($\rho=0.25$) | `0.499 ± 0.033 (+58%)` | `57.9% ± 5.3%` | `7.15 ± 1.13` | `9.12 ± 1.50` | `0.376` |
| **Unseen Red Quad — DINOv2 v2 (Ours)** | **`0.762 ± 0.033 (+142%)`** | **`90.2% ± 5.3%`** | **`18.20 ± 1.86`** | **`21.59 ± 2.90`** | **`0.511`** |
| Cheetah — Vanilla METRA → DINOv2 ($\rho=0.25$) | `0.332 → 0.374 (+13%)` | `72.7% → 74.5%` | `13.30 → 15.01` | `15.58 → 13.80` | `0.162 → 0.170` |

*\*Primary score definitions: quadruped = upright-weighted horizontal movement score; cheetah = $|\text{running speed}| / 10$ clipped to $[0, 1]$ (uprightness reported separately).*

- **Strict 3/3 zero seed overlap** across all three arms on the unseen red quadruped in both primary score (`[0.25–0.38] < [0.45–0.52] < [0.72–0.80]`) and final-half uprightness (`[3–19%] < [51–63%] < [84–97%]`), with `+52.5%` primary score and `2.5×` net displacement over ratio-matched FrameDiff.
- **Offline 4-scorer audit (`N = 16` rollouts/regime on unseen red quadruped):** DINOv2 v2 reaches **`1.000`** Walk-vs-Tumble rollout ROC-AUC (`frame AUC 0.963`, `Bal@0 = 100%`, Cohen's $d = +7.32$) vs. CLIP ViT-B/32 (`0.660–0.695`); RGB DoDont inverts Walk vs. Idle (`0.297`). On a speed-filtered flipped cheetah audit ($\ge 1.5\text{ m/s}$, 400 pairs/class), motion-only FrameDiff inverts (`0.316`) while DINOv2 static pose stays strong (`0.916` AUC; fused `0.775`).

---

## Repository Structure

```text
1952A-Final-Project/
├── README.md
├── .gitignore
└── visual_preference_transfer/
    ├── presentation/                    # Final 48x36 poster (PDF/PPTX/PNG), 3-min deck, 12-slide deck
    ├── docs/                            # Technical reports & methods/results summaries
    ├── hierarchical_dodont/             # Main Python package, online METRA coupling, Slurm scripts & artifacts
    │   ├── dino_scorer.py               # Frozen DINOv2 v2 dual-stream + asymmetric neg_only gate scorer
    │   ├── framediff_scorer.py          # Ratio-matched FrameDiff CNN control scorer
    │   ├── offline_scorer_benchmark.py  # Offline 4-scorer audit, controlled recolor & cheetah flip tests
    │   ├── obs_normalizer.py            # State-normalization presets for METRA
    │   ├── online/                      # Guided METRA training loop, replay buffer, wrappers
    │   ├── scripts/                     # Oscar/Slurm .sbatch & submission scripts
    │   ├── tests/                       # Unit & integrity tests
    │   ├── generate_*_figures.py        # Publication, slide, 3-min, and poster figure generators
    │   ├── build_slide_deck*.py         # Full (12-slide) and 3-min (6-slide) deck builders
    │   ├── build_poster.py              # 48x36 research poster builder
    │   └── artifacts/
    │       ├── oscar_results/           # Verified JSON summaries, figures/, and side-by-side MP4 videos
    │       ├── scorers/                 # Compact frozen scorer heads (DINOv2 v1/v2, FrameDiff, CLIP)
    │       ├── obs_normalizer_presets/  # Pinned state normalization presets
    │       └── comparison_cache/framediff_ratio025_all_logs/  # 3-seed FrameDiff eval logs
    ├── dodont-quadruped/                # 8 pinned source video clips (manifest.json) + RGB DoDont scorer
    └── metra-baseline/                  # Windows METRA baseline scripts + upstream METRA diff patch
```

---

## Documentation & Side-by-Side Videos
- **Detailed Technical Results:** [RESULTS_AND_METHODS_SUMMARY.md](visual_preference_transfer/docs/RESULTS_AND_METHODS_SUMMARY.md) · [VISUAL_TRANSFER_RESULTS.md](visual_preference_transfer/docs/VISUAL_TRANSFER_RESULTS.md) · [HIERARCHICAL_DODONT_README.md](visual_preference_transfer/docs/HIERARCHICAL_DODONT_README.md)
- **Side-by-Side 2M Rollout Videos (`.mp4`):**
  - [Unseen Red Quadruped: METRA vs. DINOv2 v2](visual_preference_transfer/hierarchical_dodont/artifacts/oscar_results/skill_videos/compare_norm2m_vs_dino_v2_ratio025_quad_target_long_light.mp4)
  - [Nominal Quadruped: METRA vs. DINOv2 v2](visual_preference_transfer/hierarchical_dodont/artifacts/oscar_results/skill_videos/compare_norm2m_vs_dino_v2_ratio025_quad_nominal.mp4)
  - [HalfCheetah: METRA vs. DINOv2 v2](visual_preference_transfer/hierarchical_dodont/artifacts/oscar_results/skill_videos/compare_norm2m_vs_dino_v2_ratio025_cheetah.mp4)

---

## Quick Reproduction Notes
1. **Regenerate figures, slide decks, or poster** (from inside `visual_preference_transfer/hierarchical_dodont/`):
   ```bash
   python generate_poster_figures.py && python build_poster.py
   python generate_3min_figures.py   && python build_slide_deck_3min.py
   python generate_slide_figures.py  && python build_slide_deck.py
   ```
2. **Online METRA training & Oscar Slurm sweeps:** Clone upstream `METRA` into `visual_preference_transfer/METRA/`, apply [`visual_preference_transfer/metra-baseline/metra_repo.patch`](visual_preference_transfer/metra-baseline/metra_repo.patch), and use the `.sbatch` launchers under `visual_preference_transfer/hierarchical_dodont/scripts/`.
3. **Pretrained vision backbones:** Frozen preference heads are included under `hierarchical_dodont/artifacts/scorers/` (`~1.4 MB`), while large pretrained backbones (`dinov2_vits14`, OpenAI `ViT-B/32`) auto-download on first run via PyTorch Hub / CLIP.
