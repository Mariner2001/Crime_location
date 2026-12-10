"""Run every analysis in order: python code/run_all.py (from the package folder)."""
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for script in ['01_bivariate.py', '02_multivariable.py', '03_simulation.py', '04_bounds_and_restraint.py',
               '05_figures.py']:
    t0 = time.time()
    print(f'\n========== {script}')
    runpy.run_path(str(HERE / script), run_name='__main__')
    print(f'---------- {script} done in {time.time() - t0:.1f} s')
