# Paper draft: SANC controlled study

Springer proceedings format (`llncs` class, used by LNCS/LNNS/LNEE). Target venues: SCRS 2027 conferences (LNNS/LNEE, 10–12 pages, blind review) or WCAIAA2027.

```bash
python paper/make_tables.py          # tables/, figures/, numbers.tex from results/10_controlled_study/
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Every number in `main.tex` is a macro from `numbers.tex` or a row in `tables/`, all written by `make_tables.py` from the per-image CSVs. Do not type numbers by hand.

`results/10_controlled_study/` holds copies of the Drive files `SANC/results/study/e5_seed{42,43,44}.csv`, `e5_classical.csv` and `e0/e0_per_image.csv`. `final_*` and `final_eta1_*` were regenerated here with `stats.py` and match the Drive copies.

Red `[...]` markers in the PDF are open items: `NOT VERIFIED`, `EXPERIMENT PENDING`, `TEAM`. Set `\anonfalse` in `main.tex` for the camera-ready version.
