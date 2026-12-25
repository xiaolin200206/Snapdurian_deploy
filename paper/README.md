# Figures, tables and statistics of the second manuscript

Everything here reads the released results in the other folders. No image, model or private file is needed.

```
pip install numpy pandas scipy matplotlib openpyxl
python paper/main_figures.py            # Figs. 1 to 5            -> paper/figures/
python paper/supplementary_figures.py   # figs. S1 to S6          -> paper/figures/
python paper/facts.py                   # every number in the text -> paper/results/facts.json
python paper/tables.py                  # tables S1 to S11, printed (run facts.py first)
python paper/data_s1.py                 # Data S1                 -> paper/results/Data_S1.xlsx (run facts.py first)
python paper/simulate_places.py --root .   # invented data of fig. S5 -> paper/results/simulation.csv
```

`common.py` holds the statistics: Student's *t* over animals, categories or countries, the two-way bootstrap over sources and targets, the
jackknife over countries, and the sampling account (`account`, `concentration`, `collapse`).
