# OD_Wave1_FL36

**PAI-SG Phase 2, wave 1 on FashionLetters36: S-verification of methods built on the CenterNet detector, plus two real-time segmentation models (RTX 4070 Laptop, 2026-12)**

S level = the method runs and converges on the controlled FL36 data with one setting and no tuning. Seed 777 for every item, seeds 778-780 where finished; the seed spread of the fp32 reference below shows how large a difference must be before it means anything.

## Fp32 reference CenterNet (teacher / starting point of the derived methods)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| base_fp32 | 777 | pass | mAP50_FL36_36cls | 0.578 | 7.828 -> 0.908 | 0.83 | sec_per_epoch=98.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s778 | 778 | pass | mAP50_FL36_36cls | 0.607 | 7.858 -> 0.893 | 0.83 | sec_per_epoch=98.800, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s779 | 779 | pass | mAP50_FL36_36cls | 0.587 | 7.513 -> 0.915 | 0.81 | sec_per_epoch=97.000, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s780 | 780 | pass | mAP50_FL36_36cls | 0.591 | 7.302 -> 0.915 | 0.86 | sec_per_epoch=102.600, peak_vram_gb=0.840, params=14434489 |

## Items

| repository | Phase 2 item | metric | seed 777 verdict | value (seeds) |
|---|---|---|---|---|
| [OD_Image_Precision_AMP](https://github.com/Statera-Workshop/OD_Image_Precision_AMP) | MixedPrecision | mAP50_FL36_36cls | pass | 0.606 mean over 4 seeds (range 0.573 - 0.670) |
| [OD_Image_Distill_KD](https://github.com/Statera-Workshop/OD_Image_Distill_KD) | KnowledgeDistillation | mAP50_FL36_36cls | pass | 0.564 mean over 4 seeds (range 0.553 - 0.578) |
| [OD_Image_Prune_L1Filter](https://github.com/Statera-Workshop/OD_Image_Prune_L1Filter) | StructuredPruning | mAP50_FL36_36cls | pass | 0.713 mean over 4 seeds (range 0.699 - 0.735) |
| [OD_Image_Quant_PTQ](https://github.com/Statera-Workshop/OD_Image_Quant_PTQ) | PostTrainingQuantization | mAP50_FL36_36cls | pass | 0.588 mean over 4 seeds (range 0.577 - 0.601) |
| [OD_Image_Quant_QAT](https://github.com/Statera-Workshop/OD_Image_Quant_QAT) | QuantizationAwareTraining | mAP50_FL36_36cls | pass | 0.673 mean over 4 seeds (range 0.668 - 0.680) |
| [OD_Image_PEFT_LoRA](https://github.com/Statera-Workshop/OD_Image_PEFT_LoRA) | LoRA | mAP50_FL36C | pass | 0.624 mean over 4 seeds (range 0.614 - 0.637) |
| [OD_Image_PEFT_QLoRA](https://github.com/Statera-Workshop/OD_Image_PEFT_QLoRA) | QLoRA | mAP50_FL36C | pass | 0.619 mean over 4 seeds (range 0.610 - 0.632) |
| [OD_Image_PEFT_BitFit](https://github.com/Statera-Workshop/OD_Image_PEFT_BitFit) | PEFT | mAP50_FL36C | pass | 0.474 mean over 4 seeds (range 0.455 - 0.514) |
| [OD_Image_Scaling_MultiRes](https://github.com/Statera-Workshop/OD_Image_Scaling_MultiRes) | DynamicModelScaling | mAP50@608 | pass | 0.567 mean over 4 seeds (range 0.548 - 0.593) |
| [OD_Image_Continual_EWC](https://github.com/Statera-Workshop/OD_Image_Continual_EWC) | ElasticWeightConsolidation | mAP50_FL36_36cls | pass | 0.424 mean over 4 seeds (range 0.404 - 0.447) |
| [OD_Image_Continual_LwF](https://github.com/Statera-Workshop/OD_Image_Continual_LwF) | LearningWithoutForgetting | mAP50_FL36_36cls | pass | 0.441 mean over 4 seeds (range 0.416 - 0.466) |
| [OD_Image_Continual_ER](https://github.com/Statera-Workshop/OD_Image_Continual_ER) | ExperienceReplay | mAP50_FL36_36cls | pass | 0.506 mean over 4 seeds (range 0.436 - 0.586) |
| [OD_Image_Continual_PNN](https://github.com/Statera-Workshop/OD_Image_Continual_PNN) | ProgressiveNeuralNetworks | mAP50_FL36_36cls | pass | 0.242 mean over 4 seeds (range 0.231 - 0.255) |
| [OD_Image_Adapt_TENT](https://github.com/Statera-Workshop/OD_Image_Adapt_TENT) | TestTimeAdaptation | mAP50_FL36C | pass | 0.282 mean over 4 seeds (range 0.266 - 0.302) |
| [OD_Image_Adapt_DomainRand](https://github.com/Statera-Workshop/OD_Image_Adapt_DomainRand) | DomainRandomization | mAP50_FL36_36cls | pass | 0.590 mean over 4 seeds (range 0.561 - 0.635) |
| [OD_Image_MultiTask_SharedEncoder](https://github.com/Statera-Workshop/OD_Image_MultiTask_SharedEncoder) | Shared_Visual_Encoder | mAP50_FL36_36cls | pass | 0.654 mean over 4 seeds (range 0.625 - 0.678) |
| [SEG_Semantic_RealTime_FastSCNN](https://github.com/Statera-Workshop/SEG_Semantic_RealTime_FastSCNN) | Fast-SCNN | mIoU37_FL36Seg | pass | 0.703 mean over 4 seeds (range 0.697 - 0.712) |
| [SEG_Semantic_RealTime_STDC1](https://github.com/Statera-Workshop/SEG_Semantic_RealTime_STDC1) | STDC-Seg | mIoU37_FL36Seg | pass | 0.693 mean over 4 seeds (range 0.657 - 0.720) |

## Weights (Release v1.0)

- base_fp32.pth (`86056a06553b84a9da1d7d8b1060bec62535a20f2049ba1b00d695cc5d3d1033`)

`results/s_table.csv` is the full verdict table of the 4070 Phase 2 queue at publication time (common format of every device). Code: `code/` (see each item repository for the command).
