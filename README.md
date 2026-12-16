# OD_Wave1_FL36

**PAI-SG Phase 2, wave 1 on FashionLetters36: S-verification of methods built on the CenterNet detector, plus two real-time segmentation models (RTX 4070 Laptop, 2026-12)**

S level = the method runs and converges on the controlled FL36 data with one setting and no tuning. Seed 777 for every item, seeds 778-780 where finished; the seed spread of the fp32 reference below shows how large a difference must be before it means anything.

## Fp32 reference CenterNet (teacher / starting point of the derived methods)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| base_fp32 | 777 | pass | mAP50_FL36_36cls | 0.578 | 7.828 -> 0.908 | 0.83 | sec_per_epoch=98.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s778 | 778 | pass | mAP50_FL36_36cls | 0.607 | 7.858 -> 0.893 | 0.83 | sec_per_epoch=98.800, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s779 | 779 | pass | mAP50_FL36_36cls | 0.587 | 7.513 -> 0.915 | 0.81 | sec_per_epoch=97.000, peak_vram_gb=0.840, params=14434489 |

## Items

| repository | Phase 2 item | metric | seed 777 verdict | value (seeds) |
|---|---|---|---|---|
| [OD_Image_Precision_AMP](https://github.com/Statera-Workshop/OD_Image_Precision_AMP) | MixedPrecision | mAP50_FL36_36cls | pass | 0.617 mean over 3 seeds (range 0.573 - 0.670) |
| [OD_Image_Distill_KD](https://github.com/Statera-Workshop/OD_Image_Distill_KD) | KnowledgeDistillation | mAP50_FL36_36cls | pass | 0.560 mean over 3 seeds (range 0.553 - 0.573) |
| [OD_Image_Prune_L1Filter](https://github.com/Statera-Workshop/OD_Image_Prune_L1Filter) | StructuredPruning | mAP50_FL36_36cls | pass | 0.721 mean over 2 seeds (range 0.707 - 0.735) |
| [OD_Image_Quant_PTQ](https://github.com/Statera-Workshop/OD_Image_Quant_PTQ) | PostTrainingQuantization | mAP50_FL36_36cls | pass | 0.589 mean over 2 seeds (range 0.577 - 0.601) |
| [OD_Image_Quant_QAT](https://github.com/Statera-Workshop/OD_Image_Quant_QAT) | QuantizationAwareTraining | mAP50_FL36_36cls | pass | 0.676 mean over 2 seeds (range 0.672 - 0.680) |
| [OD_Image_PEFT_LoRA](https://github.com/Statera-Workshop/OD_Image_PEFT_LoRA) | LoRA | mAP50_FL36C | pass | 0.621 mean over 2 seeds (range 0.614 - 0.629) |
| [OD_Image_PEFT_QLoRA](https://github.com/Statera-Workshop/OD_Image_PEFT_QLoRA) | QLoRA | mAP50_FL36C | pass | 0.617 mean over 2 seeds (range 0.615 - 0.620) |
| [OD_Image_PEFT_BitFit](https://github.com/Statera-Workshop/OD_Image_PEFT_BitFit) | PEFT | mAP50_FL36C | pass | 0.463 mean over 2 seeds (range 0.461 - 0.465) |
| [OD_Image_Scaling_MultiRes](https://github.com/Statera-Workshop/OD_Image_Scaling_MultiRes) | DynamicModelScaling | mAP50@608 | pass | 0.573 mean over 3 seeds (range 0.560 - 0.593) |
| [OD_Image_Continual_EWC](https://github.com/Statera-Workshop/OD_Image_Continual_EWC) | ElasticWeightConsolidation | mAP50_FL36_36cls | pass | 0.419 mean over 3 seeds (range 0.404 - 0.447) |
| [OD_Image_Continual_LwF](https://github.com/Statera-Workshop/OD_Image_Continual_LwF) | LearningWithoutForgetting | mAP50_FL36_36cls | pass | 0.449 mean over 3 seeds (range 0.428 - 0.466) |
| [OD_Image_Continual_ER](https://github.com/Statera-Workshop/OD_Image_Continual_ER) | ExperienceReplay | mAP50_FL36_36cls | pass | 0.502 mean over 2 seeds (range 0.490 - 0.514) |
| [OD_Image_Adapt_TENT](https://github.com/Statera-Workshop/OD_Image_Adapt_TENT) | TestTimeAdaptation | mAP50_FL36C | pass | 0.284 mean over 2 seeds (range 0.267 - 0.302) |
| [OD_Image_Adapt_DomainRand](https://github.com/Statera-Workshop/OD_Image_Adapt_DomainRand) | DomainRandomization | mAP50_FL36_36cls | pass | 0.597 mean over 3 seeds (range 0.561 - 0.635) |
| [OD_Image_MultiTask_SharedEncoder](https://github.com/Statera-Workshop/OD_Image_MultiTask_SharedEncoder) | Shared_Visual_Encoder | mAP50_FL36_36cls | pass | 0.678 (1 seed) |
| [SEG_Semantic_RealTime_FastSCNN](https://github.com/Statera-Workshop/SEG_Semantic_RealTime_FastSCNN) | Fast-SCNN | mIoU37_FL36Seg | pass | 0.709 mean over 2 seeds (range 0.706 - 0.712) |
| [SEG_Semantic_RealTime_STDC1](https://github.com/Statera-Workshop/SEG_Semantic_RealTime_STDC1) | STDC-Seg | mIoU37_FL36Seg | pass | 0.698 mean over 2 seeds (range 0.696 - 0.700) |

## Weights (Release v1.0)

- base_fp32.pth (`86056a06553b84a9da1d7d8b1060bec62535a20f2049ba1b00d695cc5d3d1033`)

`results/s_table.csv` is the full verdict table of the 4070 Phase 2 queue at publication time (common format of every device). Code: `code/` (see each item repository for the command).
