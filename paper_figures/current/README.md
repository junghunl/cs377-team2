# Current manuscript figures and tables

Run from the repository root with Python and Matplotlib 3.8 or later.

```sh
python paper_figures/current/figures/make_experiment_figures.py paper_figures/data
```

The script reads the per-seed AUC, evaluation, and teacher-refit CSVs plus the
teacher value ratio CSV. It writes the PDF figures and LaTeX tables in this
directory. Times New Roman is used when installed. Missing runs are marked
with dashes in the tables and omitted from the curves.
