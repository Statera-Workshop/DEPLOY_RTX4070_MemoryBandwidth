# DEPLOY_RTX4070_MemoryBandwidth

**Phase 2 item `Memory_Bandwidth_Budgeting` - S-verification (works + converges on simple data) on RTX 4070 Laptop measurements**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Memory_Bandwidth_Budgeting | none (system task; Taxonomy status field resource_validation) | none (measurement) | measurement | pass | 1.000 (1 seed) |

## Method

Device-to-device and pinned host-to-device bandwidth, and the activation memory of each model at batch 1 / 4. S-run: the harness completes with finite numbers on an RTX 4070 Laptop; it is not a Jetson, Edge-PC or driving-stack result.

Paper: measurement harness (no paper); PyTorch CUDA streams / events, nvidia-smi

## Results (workload: CenterNet ResNet-18 608 px, Fast-SCNN 608 px, flow-matching policy MLP (Phase 2 D1 checkpoints))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| het_membw | 777 | pass | measurement_ok | 1.000 | - -> - | 0.00 | peak_vram_gb=3.200 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python hetero_bench.py --mode membw --name het_membw
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
