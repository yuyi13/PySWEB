<!-- This page is the project description of the Python package on PyPI. -->
# pysweb

PySWEB is the Python package of the Sydney Soil Water-Energy Balance model (SWEB). The model estimates daily evapotranspiration (ET) and the soil moisture of 5 layers down to 1 m together, on the 30 m grid of Landsat. It takes the ET that thermal satellite images indicate as the demand on the soil column, supplies this demand as far as the water in the soil allows, and reports the part that stays unmet.

```bash
python -m pip install pysweb
pysweb demo
```

The demonstration runs the soil water balance on synthetic data, without an account or a download. In Python:

```python
import pysweb

pysweb.swb.preprocess(...)   # put rain, ET and soil on one grid and one calendar
pysweb.swb.run(...)          # one step per day; returns the path of the output file
```

- `pysweb --help` lists every command: the demonstration, the soil water balance, the ET module, the workflow for a real place, the plots, the table of daily series at a station or a probe, and the rerun of a released run from its files.
- `pysweb workflow --config FILE` runs the whole chain for a square around any place or at a point, with inputs from Google Earth Engine.
- Soil, rain, ET and weather can come from your own files in place of the global datasets.
- Three extras add optional packages: `plot` for the figures, `speed` for a faster soil water balance (`numba`), and `stations` for the observation tables of the station workflow. For example: `python -m pip install "pysweb[plot,speed]"`.

PySWEB needs Python 3.12 or later and is tested on Linux and macOS. Windows has not been tested, and some steps, such as the station workflow, use functions that Windows lacks.

The [repository](https://github.com/yuyi13/PySWEB) holds 6 [tutorials](https://github.com/yuyi13/PySWEB/tree/main/tutorials), the [pipeline](https://github.com/yuyi13/PySWEB/tree/main/pipeline) with its configurations, and guides to the [methods](https://github.com/yuyi13/PySWEB/blob/main/docs/methods.md) and the [equations](https://github.com/yuyi13/PySWEB/blob/main/docs/swb-formulation.md). The [Citation](https://github.com/yuyi13/PySWEB#citation) section of the repository names the works to cite. The code is released under the MIT licence.
