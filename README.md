
This repository contains the datasets, atmospheric models, and entry-modeling codes used in the manuscript:

> Chen, D., Catling, D. C. Sadilek, M. Bol, B. *Measured oxidation kinetics of molten iron by CO2 constrains cosmic spherule preservation and Archean atmosphere*.  Proceedings of the National Academy of Science, in press.
<p align="center">
  <img src="Batch_model/Batch_result.pdf" alt="Using Archean ICS to identify the lower limit of CO2 mixing ratio back to 2.7 Ga" width="400">
</p>

<p align="center">
  <img src="Martian/compare.pdf" alt="Compare predicted Fe ratios of ICSs on Martian surface and modern ICSs." width="400">
</p>

## Repository Contents

### 1. Archean Atmospheric Entry Model

Models used to simulate the oxidation of iron cosmic spherules (ICSs) during atmospheric entry under Archean Earth conditions. The model was initially developed by Owen Lehmer in [*Atmospheric CO2 levels from 2.7 billion years ago inferred from micrometeorite oxidation*](https://www.science.org/doi/10.1126/sciadv.aay4644).

Contents:

* One-dimensional atmospheric-entry model developed in Lehmer et al.(2020) and Chen & Catling (2026)
* Archean atmospheric composition profiles generated using photochemical modeling ([atmos](https://github.com/VirtualPlanetaryLaboratory/atmos) developed by vpl@uw)
* Simulation outputs for a range of atmospheric CO2 abundances

### 2. Martian Atmospheric Entry Model

Extension of the atmospheric-entry model to present-day Mars by incorporating Martian atmospheric structure and planetary parameters.

Contents:

* One-dimensional atmospheric-entry model adapted for Mars
* Atmospheric density and composition profiles derived from the Mars Climate Database (MCD): Mars Climate Database: https://www-mars.lmd.jussieu.fr/
* Simulation outputs for iron cosmic spherules entering the modern Martian atmosphere

### 3. Experimental Kinetics Data

Experimental measurements of Fe-CO2 oxidation kinetics conducted @Chemistry Department of University of Washington.

Contents:

* GC-MS Kinetic datasets

