# Data placement

The raw Zenodo/IEEE datasets are not redistributed in this code release.
Download them from the sources cited in the manuscript and place the following
five CSV files in this directory before running `python run_all.py`:

- `0_0_labels_all.csv`
- `0_5_labels_all.csv`
- `1_0_labels_all.csv`
- `2_0_labels_all.csv`
- `labels_with_rv.csv`

Dataset sources:

- DLR LES / virtual-lidar dataset: Zenodo, doi:10.5281/zenodo.12085035
- Wind3D 6000 field dataset: IEEE DataPort, doi:10.21227/f1ty-tr63

`labels_with_rv.csv` is the paired table linking vortex labels with the
radial-velocity retrieval used by WP3--WP5. The four `*_labels_all.csv` files
contain the complete truth-referenced label tables used by WP1.

Required columns include `LID`, `wind`, `scan`, `#Time`/`vortex age uw [s]`,
`uw height [m]`, `y_uw`/`z_uw`/`y_dw`/`z_dw`, `G_515_uw`, `cr_uw`,
`uw distance from lidar [m]`, `Conv RV`, and `conv rv G_515_uw` (see the
experiment scripts for the exact fields used in each work package).