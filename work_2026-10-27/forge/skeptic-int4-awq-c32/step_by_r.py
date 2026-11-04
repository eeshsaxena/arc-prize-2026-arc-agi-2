"""Tabulate the pure-decode step time by Running count per log (reuses step_fit.py parsing)."""
import runpy, statistics, collections
g = runpy.run_path('step_fit.py', run_name='lib')
