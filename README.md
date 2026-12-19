# Predicting Band Gaps from Chemical Composition

Machine learning models that predict a material's DFT-computed band gap from
its chemical formula alone, trained on Materials Project data.

## Overview
- **Goal:** predict band gap (eV) from composition, with an honest evaluation
  and an analysis of where and why the model fails.
- **Data:** 67,126 near-stable compounds from the Materials Project
  (energy above hull <= 0.05 eV/atom, 1-4 elements). About 48% are metals
  (band gap = 0).
- **Features:** 132 composition features per material, computed with
  matminer's Magpie preset (statistics of elemental properties such as
  electronegativity, valence electron counts, and melting point).
- **Models:** mean baseline, random forest, XGBoost (default settings, untuned).

## Method
1. Queried the Materials Project API for formulas and band gaps.
2. Converted each formula into 132 numerical features.
3. Split the data 80/20 (53,824 train / 13,302 test), **grouped by chemical
   formula**, so different crystal structures of the same formula never
   appear on both sides of the split. This prevents data leakage that would
   inflate the test score.
4. Trained and compared the models, then analyzed errors and feature
   importance.

## Results
| Model | MAE (eV) | R² |
|---|---|---|
| Mean baseline | 1.379 | 0.000 |
| Random forest | 0.344 | 0.868 |
| XGBoost | 0.379 | 0.860 |

The random forest reduced error by about 75% relative to the baseline.
Random forest and XGBoost were close, and neither was tuned, so this is not
evidence that one algorithm is better in general.

![Band gap distribution](BandGapHistogram.png)
![Predicted vs actual](ParityPlot.png)

## Findings
- The dataset is close to half metals. Metals were predicted well on average
  (MAE 0.168 eV; 11% predicted above 0.5 eV). Non-metals had higher error
  (MAE 0.506 eV) and account for most of the total error.
- The model underpredicts wide-gap materials (> 5 eV), likely because few
  training examples exist there.
- Among the largest errors were rare-earth compounds (Pr, Dy, Tb), which are
  likely hard because composition-only features do not capture f-electron
  behavior, and a handful of zero-gap labels for compounds that resemble
  wide-gap insulators (e.g., phosphates). A check found that only 3.7% of
  oxides/fluorides/chlorides without d- or f-block metals were labeled
  zero-gap, and some of these may be genuinely metallic (e.g., oxygen-poor or
  mixed-valence compounds), so label noise appears to be a minor factor.
- Two importance methods (impurity-based and permutation importance on a
  3,000-row test sample) agreed that the melting point of the dominant
  element and d- and p-valence electron counts were the most influential
  features. The periodic-table column of the right-most element also ranked
  highly in the permutation analysis, consistent with halogen- and
  oxygen-containing compounds tending to be wide-gap insulators. Mean
  electronegativity ranked in the middle.

![Impurity importance](TopFeatures.png)
![Permutation importance](PermutationImp.png)

## Limitations
- Labels are DFT-computed band gaps, which systematically underestimate
  experimental values, so the model imitates a calculation, not reality.
- Composition-only features ignore crystal structure.
- Models were not hyperparameter-tuned, and results come from a single
  train/test split.
- Importance rankings can shift between methods because many features are
  correlated.

## Future work
- Two-stage model: classify metal vs. non-metal, then regress the gap.
- Add structure-based features or compare against a graph neural network.
- Hyperparameter tuning with cross-validation, and better handling of
  rare-earth compounds.

## How to run
1. Get a free API key from materialsproject.org (Dashboard).
2. Open `material_property_predictor.ipynb` in Google Colab.
3. Add your key as a Colab Secret named MP_API_KEY (key icon in the sidebar)
   and enable notebook access.
4. Run the cells from top to bottom. The data download and featurization take
   several minutes.

## Tools
Python, pandas, scikit-learn, XGBoost, pymatgen, matminer, mp-api, matplotlib.

## Acknowledgments and references
- Data: The Materials Project. A. Jain et al., APL Materials 1, 011002 (2013).
- Features: L. Ward et al., npj Computational Materials 2, 16028 (2016)
  (Magpie); L. Ward et al., Computational Materials Science 152, 60 (2018)
  (matminer).
