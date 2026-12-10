# Raw data

Input catalogues, not tracked in git (too large).

- `multidark_fil_2026-12-08.csv` (current): MultiDark galaxy mock (box, L = 1000 h^-1 Mpc), one file
  with `x, y, z` (h^-1 Mpc), `mag_r, mag_g` (absolute magnitudes), `ifil` (nearest DisPerSE filament),
  `dfil` (distance to it, h^-1 Mpc), `long` (its length). Read by `load_catalog` in
  `src/multidark_data_loader.py` (the file name is `CATALOGUE` there): `x, y, z`, `mag_r` as
  `mag_abs_r` and `dfil` as `dist_fil`.
- `to_mock.csv` + `mock_withfilament.csv`: the catalogue before 2026-12-08 (positions and
  magnitudes; `dist_fil`, same galaxies and order). The pair of 2026-12-02 is in
  `incoming_2026-12-02/`, the older pair in `mock_withfilament_OLD.zip`. Only
  `notebooks/exploratory/catalogue_check.ipynb` still reads them.
