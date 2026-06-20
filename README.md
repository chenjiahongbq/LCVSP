# Learning Cross-View Semantic Priors for Single-Reference Unseen Object Pose Estimation

This repository hosts the paper page and supporting materials for:

**Learning Cross-View Semantic Priors for Single-Reference Unseen Object Pose Estimation**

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

## Project Page

- Project page: https://chenjiahongbq.github.io/LCVSP/

## Paper

- Local PDF in this repository: `main.pdf`

## Code Release

Code, data, and pretrained models will be released after the paper is accepted.

## Citation

If you find this work useful, please consider citing it after the paper is publicly available.
