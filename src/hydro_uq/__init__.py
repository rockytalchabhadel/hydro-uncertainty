"""
hydro_uq: Climate Data Preparation, Uncertainty Quantification, and Visualization
for Hydrologic Projections.

Provides:
  1. Climate Forcing Preparation (NASA/GDDP-CMIP6 GEE download & unified SWAT bias correction)
  2. SWAT Output Binding (combine daily .rch ensemble runs into mega_data.parquet / .csv)
  3. Uncertainty Quantification (Hierarchical variance decomposition, Random Forest, GAM Spline Ridge)
  4. Publication-grade Plotting (UQ comparisons & hydrologic projection diagnostics)
  5. End-to-end CLI pipeline (`hydro-uq`).
"""

__version__ = "1.0.0"
