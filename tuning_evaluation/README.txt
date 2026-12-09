Member 4 — Tuning and Evaluation

Open Member4_Report.html for the complete report, tables and graphs.
Report_Section.txt contains copy-ready report prose.
results/ contains all nine trials, histories, predictions, metrics, SVG figures and fitted weights.

Reproduce with Python 3 and numpy/pandas installed:
  python run_evaluation.py
  python build_report.py

Inputs/dataset.npz and member3_network.py were copied from the supplied ZIP. The source model is reused without changing its math. run_evaluation.py skips its original main function and plotting import. No network access is required to run the scripts. The included model weights expect the exact supplied 111-feature order; they are not a complete raw-listing preprocessing pipeline.
