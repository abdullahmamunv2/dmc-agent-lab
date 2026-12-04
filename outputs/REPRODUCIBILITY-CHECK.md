# Reproducibility check: original vs clean-copy rerun

Original: `/Users/abdullahalmamun/dmc-lab-study`  
Clean copy: `/Users/abdullahalmamun/dmc-lab-study/_clean_rerun`

| what | files compared | identical |
|---|---|---|
| inputs | 1 | 1 |
| splits+configs | 28 | 28 |
| group file and masks | 4 | 4 |
| fits | 85 | 85 |
| tables | 11 | 11 |
| analysis | 1 | 1 |

**Result: all identical (exact equality, no tolerance used).** Largest absolute numeric difference (run times excluded): 0. Run times (`seconds` fields) are excluded from the comparison. Plan tolerances (§13): 1e-9 g/g for numpy/scikit-learn metrics, 1e-4 g/g for the CNN (not run).

