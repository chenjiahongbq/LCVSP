# Learning Cross-View Semantic Priors for Single-Reference Unseen Object Pose Estimation

## Authors

Jiahong Chen, Jinghao Wang, Ziwen Wang, Zi Wang, Banglei Guan, and Qifeng Yu

## Affiliations

- College of Aerospace Science and Engineering, National University of Defense Technology
- Hunan Provincial Key Laboratory of Image Measurement and Vision Navigation

## Abstract

Single-reference unseen object 6D pose estimation reduces object onboarding by estimating poses of arbitrary novel objects from only one reference view.
Recent correspondence-based pipelines have achieved robust performance with vision foundation model (VFM) features.
However, they typically treat these features as intra-view descriptors, leaving dense visual-semantic cues, including appearance, structure, and context, insufficiently exchanged across views before geometric decoding.
Consequently, the decoded point features may lack joint semantic and geometric discriminability, making correspondence estimation still difficult in challenging cases.
Instead of processing features independently, we build the correspondence pipeline around an early cross-view semantic prior.
Specifically, cross-view semantic interaction (CVSI) enables dense query and reference VFM tokens to exchange semantic context and form a cross-view prior.
Nevertheless, direct CVSI may disturb the VFM token structure, while the resulting semantic prior still needs 3D representation consistency for rigid correspondence.
To make this CVSI prior reliable for 3D correspondence learning, we introduce two complementary training-time constraints: the intra-view structure preservation (IVSP) loss preserves the original intra-view token affinity structure during interaction, while the reference-anchored geometric consistency (RAGC) loss enforces spatial representation consistency of decoded point features.
The final pose is recovered from learned correspondences through weighted SVD.
We further construct a challenging view-pair protocol from the BOP Challenge datasets YCB-V and TUD-L to evaluate robustness in difficult matching scenarios.
Extensive experiments on six benchmarks under different view-pair settings show that our method achieves state-of-the-art performance while maintaining comparable inference speed.

## Motivation

Single-reference unseen object pose estimation aims to recover the 6D pose of arbitrary novel objects from only one reference observation.
Although recent correspondence-based methods benefit from vision foundation model (VFM) features, they often use these features as independent intra-view descriptors.
As a result, dense appearance, structure, and contextual cues are not sufficiently exchanged between the query and reference views before geometric decoding, which can make the decoded point features noisy and lead to false correspondences under large viewpoint changes or partial observations.

Our motivation is to move cross-view reasoning earlier in the pipeline.
By building a dense cross-view semantic prior before 3D correspondence decoding, the query and reference representations can be mutually conditioned, making the final matching features more semantically aligned and geometrically reliable.

<p align="center">
  <img src="images/teaser.png" alt="Teaser comparing independent intra-view descriptors with our dense cross-view semantic prior" width="68%">
</p>

## Method

We propose a correspondence-based RGB-D pipeline centered on **cross-view semantic interaction (CVSI)**.
Given a query view and a single reference view, frozen VFMs first extract dense image tokens.
CVSI then lets query and reference tokens exchange semantic context, producing cross-view conditioned features that are projected into sparse point features and decoded together with geometric embeddings from the sampled point clouds.
A geometric transformer predicts discriminative point features and overlap scores, after which point-cloud matching and weighted SVD recover the final 6D pose.

To make the cross-view prior reliable for rigid correspondence learning, we introduce two training-time constraints.
The **intra-view structure preservation (IVSP)** loss keeps the original VFM token affinity structure from being disrupted during interaction, while the **reference-anchored geometric consistency (RAGC)** loss enforces spatially consistent point representations anchored to the reference geometry.

<p align="center">
  <img src="images/pipeline.png" alt="Pipeline of the proposed cross-view semantic prior learning framework" width="100%">
</p>

## Project Page

- Project page: https://chenjiahongbq.github.io/LCVSP/
- GitHub repository: [chenjiahongbq/LCVSP](https://github.com/chenjiahongbq/LCVSP)

## Code Release

Code, data, and pretrained models will be released after the paper is accepted.

## Citation

If you find this work useful, please consider citing it after the paper is publicly available.
