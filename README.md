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
| base_fp32_s781 | 781 | pass | mAP50_FL36_36cls | 0.640 | 7.760 -> 0.852 | 0.86 | sec_per_epoch=102.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s782 | 782 | pass | mAP50_FL36_36cls | 0.568 | 7.293 -> 0.925 | 0.84 | sec_per_epoch=100.500, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s783 | 783 | pass | mAP50_FL36_36cls | 0.601 | 7.605 -> 0.879 | 0.84 | sec_per_epoch=100.400, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s784 | 784 | pass | mAP50_FL36_36cls | 0.605 | 8.330 -> 0.880 | 0.85 | sec_per_epoch=100.900, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s785 | 785 | pass | mAP50_FL36_36cls | 0.450 | 7.577 -> 1.039 | 0.87 | sec_per_epoch=103.300, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s786 | 786 | pass | mAP50_FL36_36cls | 0.610 | 7.803 -> 0.861 | 0.86 | sec_per_epoch=102.300, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s787 | 787 | pass | mAP50_FL36_36cls | 0.588 | 7.635 -> 0.921 | 0.85 | sec_per_epoch=101.900, peak_vram_gb=0.840, params=14434489 |

## Items

| repository | Phase 2 item | metric | seed 777 verdict | value (seeds) |
|---|---|---|---|---|
| [OD_Image_Precision_AMP](https://github.com/Statera-Workshop/OD_Image_Precision_AMP) | MixedPrecision | mAP50_FL36_36cls | pass | 0.599 mean over 11 seeds (range 0.548 - 0.670) |
| [OD_Image_Distill_KD](https://github.com/Statera-Workshop/OD_Image_Distill_KD) | KnowledgeDistillation | mAP50_FL36_36cls | pass | 0.570 mean over 11 seeds (range 0.553 - 0.600) |
| [OD_Image_Prune_L1Filter](https://github.com/Statera-Workshop/OD_Image_Prune_L1Filter) | StructuredPruning | mAP50_FL36_36cls | pass | 0.714 mean over 10 seeds (range 0.653 - 0.751) |
| [OD_Image_Quant_PTQ](https://github.com/Statera-Workshop/OD_Image_Quant_PTQ) | PostTrainingQuantization | mAP50_FL36_36cls | pass | 0.582 mean over 10 seeds (range 0.449 - 0.640) |
| [OD_Image_Quant_QAT](https://github.com/Statera-Workshop/OD_Image_Quant_QAT) | QuantizationAwareTraining | mAP50_FL36_36cls | pass | 0.679 mean over 10 seeds (range 0.555 - 0.731) |
| [OD_Image_PEFT_LoRA](https://github.com/Statera-Workshop/OD_Image_PEFT_LoRA) | LoRA | mAP50_FL36C | pass | 0.577 mean over 10 seeds (range 0.123 - 0.684) |
| [OD_Image_PEFT_QLoRA](https://github.com/Statera-Workshop/OD_Image_PEFT_QLoRA) | QLoRA | mAP50_FL36C | pass | 0.494 mean over 8 seeds (range 0.010 - 0.679) |
| [OD_Image_PEFT_BitFit](https://github.com/Statera-Workshop/OD_Image_PEFT_BitFit) | PEFT | mAP50_FL36C | pass | 0.483 mean over 8 seeds (range 0.455 - 0.519) |
| [OD_Image_Scaling_MultiRes](https://github.com/Statera-Workshop/OD_Image_Scaling_MultiRes) | DynamicModelScaling | mAP50@608 | pass | 0.557 mean over 11 seeds (range 0.526 - 0.593) |
| [OD_Image_Continual_EWC](https://github.com/Statera-Workshop/OD_Image_Continual_EWC) | ElasticWeightConsolidation | mAP50_FL36_36cls | pass | 0.424 mean over 10 seeds (range 0.404 - 0.447) |
| [OD_Image_Continual_LwF](https://github.com/Statera-Workshop/OD_Image_Continual_LwF) | LearningWithoutForgetting | mAP50_FL36_36cls | pass | 0.442 mean over 10 seeds (range 0.402 - 0.491) |
| [OD_Image_Continual_ER](https://github.com/Statera-Workshop/OD_Image_Continual_ER) | ExperienceReplay | mAP50_FL36_36cls | pass | 0.522 mean over 10 seeds (range 0.436 - 0.586) |
| [OD_Image_Continual_PNN](https://github.com/Statera-Workshop/OD_Image_Continual_PNN) | ProgressiveNeuralNetworks | mAP50_FL36_36cls | pass | 0.272 mean over 10 seeds (range 0.227 - 0.356) |
| [OD_Image_Adapt_TENT](https://github.com/Statera-Workshop/OD_Image_Adapt_TENT) | TestTimeAdaptation | mAP50_FL36C | pass | 0.286 mean over 10 seeds (range 0.155 - 0.381) |
| [OD_Image_Adapt_DomainRand](https://github.com/Statera-Workshop/OD_Image_Adapt_DomainRand) | DomainRandomization | mAP50_FL36_36cls | pass | 0.579 mean over 11 seeds (range 0.499 - 0.635) |
| [OD_Image_MultiTask_SharedEncoder](https://github.com/Statera-Workshop/OD_Image_MultiTask_SharedEncoder) | Shared_Visual_Encoder | mAP50_FL36_36cls | pass | 0.630 mean over 10 seeds (range 0.596 - 0.678) |
| [SEG_Semantic_RealTime_FastSCNN](https://github.com/Statera-Workshop/SEG_Semantic_RealTime_FastSCNN) | Fast-SCNN | mIoU37_FL36Seg | pass | 0.706 mean over 10 seeds (range 0.687 - 0.725) |
| [SEG_Semantic_RealTime_STDC1](https://github.com/Statera-Workshop/SEG_Semantic_RealTime_STDC1) | STDC-Seg | mIoU37_FL36Seg | pass | 0.684 mean over 10 seeds (range 0.603 - 0.723) |
| [OD_Image_Adapt_DANN](https://github.com/Statera-Workshop/OD_Image_Adapt_DANN) | SimToReal_Adaptation | mAP50_FL36C | pass | 0.197 mean over 4 seeds (range 0.099 - 0.329) |
| [OD_Image_Scaling_AdaptiveRes](https://github.com/Statera-Workshop/OD_Image_Scaling_AdaptiveRes) | AdaptiveInference | mAP50_FL36_36cls | pass | 0.567 (1 seed) |

## Weights (Release v1.0)

- base_fp32.pth (`86056a06553b84a9da1d7d8b1060bec62535a20f2049ba1b00d695cc5d3d1033`)

`results/s_table.csv` is the full verdict table of the 4070 Phase 2 queue at publication time (common format of every device). Code: `code/` (see each item repository for the command).
