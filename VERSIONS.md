# MixGS local versions

This is a single source repository. Versions are Git tags and commits, not
separate copies of the complete codebase.

| Version | Meaning | Primary configuration |
| --- | --- | --- |
| Upstream | Original MixGS implementation and original scene configs | `config/*_mixgs.yaml` |
| A1 | Residual-guided growth experiment | `config/saint_joseph_mixgs_a1_residual.yaml` |
| A2 | Sensitivity-guided Fine Hash and progressive GS2 growth baseline | `A2` Git tag and `config/saint_joseph_mixgs_a2_*.yaml` |
| A3 | A2 plus stable positive GS1 scale and `0.1` opacity initialization | `A3` Git tag and `config/saint_joseph_mixgs_a3_300k.yaml` |

The current version is also recorded in the root `VERSION` file.

## A3 changes from A2

- Capture the coarse Gaussian scales once, before joint training, as an
  immutable detached reference.
- Decode every GS1 scale as a positive bounded ratio in `[0.05, 2.0]` of that
  reference. A zero decoder logit starts at ratio `0.5`.
- Use the same frozen reference for scale conditioning, so later coarse-scale
  optimization cannot drag GS1 scale indirectly.
- Initialize the GS1 opacity head uniformly at `0.1` by zeroing its weight and
  setting its bias to `logit(0.1)`.
- Save and restore the frozen scale reference in training checkpoints and
  decoder bundles.
- Expose raw scale logits and decoded scale ratios in `decoded_data` for
  diagnostics.

A2 checkpoints intentionally cannot resume as A3 because they do not contain
the initial scale snapshot and their decoder outputs have different semantics.
Start A3 from the coarse PLY, or resume from an A3 checkpoint.

## Switching versions

```bash
git switch --detach A2
git switch --detach A3
```

Return to ongoing development with:

```bash
git switch main
```

## A3 Saint Joseph training

```bash
python train_mixgs.py --config config/saint_joseph_mixgs_a3_300k.yaml
```
