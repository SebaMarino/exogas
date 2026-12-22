# Welcome to exogas by Dr. Sebastian Marino

Exogas is a python package to simulate the evolution of gas in a debris disc including:

- viscous evolution
- CO photodissociation
- self-shielding
- carbon shielding

It has two different modules. One for modelling the radial evolution
and another to model the vertical evolution at the belt centre.

> **Work in preparation (branch `vertical-hydrogen`).** The multi-species vertical model
> (`exogas/vertical_simulation_multispec.py`, with H₂O, OH, H₂, H, O, 13CO and C18O), the new shielding tables
> (`exogas/photodissociation/fast_shielding.npz` and `isotopologue_shielding.npz`) and their example notebook
> (`docs/examples/Example_vertical_multispec.ipynb`) are under development and testing. They should
> not be used before their publication (Marino et al. in prep).

## Installation

Clone the repository and install it with pip:

```bash
git clone https://github.com/SebaMarino/exogas.git
cd exogas
pip install .
```

## Usage

See jupyter notebook examples of how to run simulations for the [radial evolution](https://github.com/SebaMarino/exogas/blob/main/docs/examples/Example_radial_evolution.ipynb) and the [vertical evolution](https://github.com/SebaMarino/exogas/blob/main/docs/examples/Example_vertical_evolution.ipynb).

## Credits

If you use it for a project please cite Marino et al. 2020, MNRAS, Volume 492, Issue 3, p.4409-4429 (https://ui.adsabs.harvard.edu/abs/2020MNRAS.492.4409M/abstract) and Marino et al. 2022 (submitted).
