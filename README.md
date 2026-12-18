# 6G-Twin UC2 SC1

## Overview

This repository is intended to accompany the following publication:

**E. A. Beyazıt, A. Belogaev, M. C. Botero and J. Famaey**, “Adaptive Position-Guided Multi-Armed Bandit for Beam Refinement in mmWave RIS,” *ICC 2026 – IEEE International Conference on Communications*, Glasgow, United Kingdom, 2026, pp. 1–6. DOI: [10.1109/ICC59461.2026.11587962](https://doi.org/10.1109/ICC59461.2026.11587962).

The work investigates beam management in reconfigurable intelligent surface (RIS)-assisted millimeter-wave (mmWave) communications. The proposed approach combines position information (PI), multi-armed bandit (MAB) learning using an upper confidence bound (UCB) selection rule, and two-stage adaptive codebook refinement to reduce beam-training overhead under position uncertainty.

## Repository Contents

### Proposed Algorithm

- [`PI_based_MAB_adaptive_codebook_ICC26.m`](./PI_based_MAB_adaptive_codebook_ICC26.m)

  Adaptive position-guided multi-armed bandit (MAB) algorithm
  combining position information, Gaussian prior initialization,
  UCB-based beam selection, and two-stage adaptive codebook
  refinement.

  Configurable parameters:
  - `maxTrials`: Beam evaluation budget (15 or 30).
  - `sigma_pos`: Position uncertainty (0, 3 or 5 meters).
  - `N_trials`: Number of Monte Carlo trials.

### Baseline Algorithms

- [`MAB_based_codebook_ICC26.m`](./MAB_based_codebook_ICC26.m)

  Conventional MAB-based beam selection over a fixed angular
  codebook, without position-guided initialization or adaptive
  codebook refinement.

  Configurable parameters:
  - `maxTrials`: Beam evaluation budget (15 or 30).
  - `Q`: Full codebook size (450).
  - `alpha`: UCB exploration parameter (2).

- [`PI_based_codebook_ICC26.m`](./PI_based_codebook_ICC26.m)

  Position information (PI)-based beam selection. Candidate beams
  are ranked according to their angular distance from the
  position-derived direction, and the selected subset is
  exhaustively evaluated.

  Configurable parameters:
  - `N_beams_PI`: Beam sweeping budget (30 or 450).
  - `Q`: Full codebook size (450).
  - `sigma_pos`: Position uncertainty (0, 3 or 5 meters).

- [`Hierarchical_beam_sweeping.m`](./Hierarchical_beam_sweeping.m)

  Parallelized exhaustive beam sweeping over predefined BS and
  RIS angular grids, associated with the hierarchical beam
  search baseline.

  Configurable parameters:
  - `txAzBeams`: BS azimuth angles.
  - `txElBeams`: BS elevation angles.
  - `risAzBeams`: RIS azimuth angles.
  - `risElBeams`: RIS elevation angles.
  - `totalComb`: Total beam combinations (6400 by default).

### Raw Simulation Data

- [`ICC26_rawdata1.zip`](./ICC26_rawdata1.zip)
- [`ICC26_rawdata2.zip`](./ICC26_rawdata2.zip)

These archives contain MATLAB simulation data obtained by the Proposed Alogrithm associated with
the ICC 2026 study.

### Implementation Notes

The angular beam configurations are parameterized using the
`RISOrientation` property of the CDL-based channel model.
RIS reflection coefficients and MRT precoding weights are
optimized separately.

Some scripts include subsequent modifications. Exact numerical
reproduction of all published results using the current
repository versions has not yet been verified.

## Software requirements

- MATLAB R2024b (the release used in the published evaluation).
- 5G Toolbox and the applicable MathWorks pre-6G simulation helpers.
- Phased Array System Toolbox, Statistics and Machine Learning Toolbox and any other dependencies as required by the specific scripts and helper versions. The complete toolbox list should be verified in MATLAB.

The RIS channel model uses `hpre6GRISChannel` and two `nrCDLChannel` objects. Other direct or indirect helper dependencies include:

```text
hpre6GRISChannel.m
pre6GCarrierConfig.m
pre6GPDSCHConfig.m
hpre6GOFDMInfo.m
hpre6GOFDMModulate.m
hpre6GPDSCH.m
hpre6GPDSCHIndices.m
hpre6GPDSCHDMRS.m
hpre6GPDSCHDMRSIndices.m
hpre6GResourceGrid.m
hpre6GPerfectChannelEstimate.m
```

Additional dependencies may be needed. Obtain the compatible MathWorks helper files from their original distribution or an appropriately licensed installation. Third-party helper files should only be included in this repository where redistribution is permitted.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{Beyazit2026Adaptive,
  author    = {Beyazıt, Esra Aycan and Belogaev, Andrey and Camelo Botero, Miguel and Famaey, Jeroen},
  title     = {Adaptive Position-Guided Multi-Armed Bandit for Beam Refinement in mmWave RIS},
  booktitle = {ICC 2026 - IEEE International Conference on Communications},
  year      = {2026},
  address   = {Glasgow, United Kingdom},
  pages     = {1--6},
  doi       = {10.1109/ICC59461.2026.11587962}
}
```

## Authors and contact

Esra Aycan Beyazıt, Andrey Belogaev, Miguel Camelo Botero and Jeroen Famaey — University of Antwerp – imec, IDLab, Antwerp, Belgium.

Contact: esra.aycanbeyazit@uantwerpen.be

## Licensing

Repository licensing is to be confirmed by the authors and the relevant rights holders. MathWorks and other third-party materials remain subject to their respective licenses and copyright notices. The publication is subject to IEEE copyright terms.
