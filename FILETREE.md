# Repository file tree

```text
.
├── .gitattributes                         # Git text normalization
├── .gitignore                             # Local Python cache and virtual environment
├── .github/workflows/
│   ├── archive-check.yml                  # Existing archive verification
│   ├── landmark-ab.yml                    # Synthetic landmark A/B checks
│   ├── landmark-mesh.yml                  # Synthetic contour and mesh checks
│   └── research-inspection.yml            # Existing inspection and research controls
├── README.md                              # Start here: prepare and upload a reference still
├── FILETREE.md                            # This source inventory
├── SESSION.md                             # Public source and research status
├── LICENSES/GPL-3.0-only.txt              # License for standalone code with SPDX headers
├── docs/
│   ├── reference-preparation.md           # Exact chromakey, training audit and framing evidence
│   ├── landmark-vision.md                 # Landmark correspondence benchmark
│   ├── landmark-ray-correction.md         # Geometry, ray reconstruction and projection findings
│   └── supervisor.md                     # Linux supervisor usage
├── hy3dpaint/
│   ├── host_memory.py                     # Linux kernel memory admission and accounting
│   └── residency.py                       # Shared lease and reclamation checks
├── scripts/
│   ├── prepare_reference_key.py           # Straight-alpha PNG prep from a still
│   ├── landmark_vision.py                 # Independent landmark proposal methods
│   └── watchdog.py                        # systemd-scoped external command supervision
└── tools/ray_reconstruction.py            # Analytical sparse-ray allocation and AO filtering
```
