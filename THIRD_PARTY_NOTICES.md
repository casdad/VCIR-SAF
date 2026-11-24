# Third-party notices

This repository does not vendor third-party source code. The following external
projects are used as dependencies or as the source of the official comparison
numbers reported in the manuscript.

| Project | Use in this repository | Licence / distribution |
|---|---|---|
| [DINOv2](https://github.com/facebookresearch/dinov2) | frozen ViT-S/14 feature extractor; the user installs the source tree and `dinov2_vits14_pretrain.pth` | Apache-2.0; not redistributed |
| [PatchCore](https://github.com/amazon-science/patchcore-inspection) | official PatchCore row in Table 3, run externally | Apache-2.0; not redistributed |
| [MuSc](https://github.com/xrli-U/MuSc) | official zero-shot MuSc row in Tables 3 and 16, run externally | see upstream repository; not redistributed |
| [SubspaceAD](https://github.com/go-restream/SubspaceAD) | official SubspaceAD row in Table 3, run externally | see upstream repository; not redistributed |
| FastRef, VisionAD, DT20 / MRH | adapted reimplementations in `vcirsaf/engine/baselines.py` | this repository's MIT licence; they are not the authors' official code |
| Real-IAD, MANTA-Tiny, VisA, MVTec AD, MVTec LOCO | evaluation datasets | each dataset's own terms; not redistributed |

The adapted baseline code is clearly marked as adapted in the module docstring.
It is not a substitute for the authors' official implementations and must not be
described as such.
