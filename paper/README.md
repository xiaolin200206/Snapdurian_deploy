# Figures, tables and statistics of the second manuscript

"The value of new data depends on how many places a model has already seen". Everything here reads the released results in the other folders.
No image, model or private file is needed.

```
pip install numpy pandas scipy matplotlib openpyxl
python paper/main_figures.py            # Figs. 1 to 5            -> paper/figures/
python paper/supplementary_figures.py   # figs. S1 to S7          -> paper/figures/
python paper/facts.py                   # every number in the text -> paper/results/facts.json
python paper/tables.py                  # tables S1 to S11, printed (run facts.py first)
python paper/data_s1.py                 # Data S1                 -> paper/results/Data_S1.xlsx (run facts.py first)
python paper/simulate_places.py --root .   # invented data of fig. S6 -> paper/results/simulation.csv
```

`common.py` holds the statistics: Student's *t* over animals, categories or countries, the two-way bootstrap over sources and targets, the
jackknife over countries, and the sampling account (`account`, `concentration`, `collapse`).

`results/` also holds four small tables that were made from the metadata of the public releases: the images of each country in the Functional Map of the
World and of each camera location in iWildCam (`count_places.py`, Fig. 5), and the number of villages of PovertyMap in each half-degree cell with the outline of
Africa from Natural Earth (`map_of_villages.py`, Fig. 2A). They contain no image and no position of a village or a camera.
