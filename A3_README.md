# A3 standalone snapshot

This branch contains the complete MixGS A3 source at commit `d0c3da7`, before
the B1/B2/B3/B4 mesh experiments. It includes the training, rendering, and
evaluation code together with these Saint Joseph configurations:

- `config/saint_joseph_mixgs_a3_150k.yaml` — 150,000-step AutoDL run, with joint training from step 25,000.
- `config/saint_joseph_mixgs_a3_300k.yaml` — 300,000-step local run.
- `config/saint_joseph_mixgs_a3_probe_100.yaml` — short setup check.

Install dependencies using the main [README](README.md), then set
`source_path`, `pretrain_path`, and `model_path` in the chosen YAML file to
locations on the training machine. The image dataset and pretrained coarse
point cloud are external inputs; they are not part of this source repository.

For the 150K AutoDL configuration:

```bash
python train_mixgs.py \
  --config config/saint_joseph_mixgs_a3_150k.yaml \
  --test_iterations 50000 100000 150000 \
  --save_iterations 50000 100000 150000 \
  --checkpoint_iterations 50000 100000 150000 \
  --diagnostic_interval 100
```

The original A3 code and configuration are unchanged in this branch. This
file only documents how to use the snapshot.
