# Predicting Band Gaps from Chemical Formulas

I'm a Nanoengineering student at UC San Diego. I built this to learn how machine learning is used in materials research, and wanted to start with something I've learned about, so I'm using band gap prediction.

## Background

**Band gap.** The band gap is the energy (in eV) an electron needs to jump
from a material's valence band to its conduction band. It decides how the
material conducts electricity. Metals have a band gap of 0, semiconductors
have small gaps (roughly 0.1 to 3 eV), and insulators have large ones. It
matters for things like solar cells, LEDs, and electronics.

**DFT.** Density functional theory is a quantum-mechanical method for
estimating a material's properties on a computer. It's much cheaper than
running experiments, but it still takes a lot of computing time when you have
thousands of compounds. The idea behind my project is that a trained model
could give a quick estimate of the DFT result without running a new
calculation.

**The Materials Project.** This is an open database of DFT calculations for
over 100,000 inorganic compounds. Every band gap in my project is a DFT value
from this database.

## Data

I used the Materials Project API (the `mp-api` package) to download 67,126
compounds. I filtered them in two ways:

- **Energy above hull of 0.05 eV/atom or less.** Energy above hull measures
  how far a compound is from being thermodynamically stable (0 means stable).
  This filter keeps compounds that could realistically exist instead of
  purely hypothetical ones.
- **1 to 4 elements**, to keep the download manageable.

About 48% of the compounds are metals with a band gap of exactly 0. That
ended up shaping a lot of my analysis.

![Band gap distribution](BandGapDist.png)

## Method

**Features.** A model can't read "Fe2O3," so I turned each formula into 132
numbers using matminer's Magpie preset. For each of 22 elemental properties
(electronegativity, melting point, number of valence electrons, and others),
it calculates six statistics across the elements in the compound: mean,
minimum, maximum, range, average deviation, and mode. So 22 properties times
6 statistics gives 132 features. For example, `mode MeltingT` is the melting
point of the most abundant element in the compound. These features only
describe the composition, not the crystal structure.

**Train/test split.** The Materials Project often has several entries with the
same formula but different crystal structures. If one ended up in the training
set and another in the test set, the model would be tested on something very
close to what it had already seen, and my score would look better than it
really is. To avoid that, I used scikit-learn's `GroupShuffleSplit` grouped by
formula, so all versions of a formula stay on the same side of the split. The
split is 80/20, with 53,824 training compounds and 13,302 test compounds.

**Models.** I trained three:

| Model | What it does | Settings |
|---|---|---|
| Mean baseline | Always predicts the average training band gap | None |
| Random forest | Averages the predictions of many decision trees, each trained on a random sample of the data | 300 trees |
| XGBoost | Builds trees one at a time, with each one correcting the mistakes of the previous ones | 500 trees, learning rate 0.05, max depth 6 |

I included the baseline so I could tell whether the real models were
actually learning something. I didn't tune any hyperparameters.

## Results

| Model | MAE (eV) | R² |
|---|---|---|
| Mean baseline | 1.379 | 0.000 |
| Random forest | 0.344 | 0.868 |
| XGBoost | 0.379 | 0.860 |

MAE (mean absolute error) is the average size of the miss in eV, so the
random forest's predictions are off by about a third of an eV on average. R²
is the share of the variation in band gap that the model explains. A 0 means
it's no better than guessing the average, and 1 would be perfect. The random
forest cut the error by about 75% compared with the baseline. The gap between
the random forest and XGBoost is small and I didn't tune either one, so I
don't think this shows that one algorithm is better in general.

In the parity plot below, each dot is one test compound. The x-axis is the
DFT band gap and the y-axis is the model's prediction. Dots on the red line
are perfect predictions.

![Predicted vs actual](ParityPlot.png)

## Error analysis

**Metals weren't the main problem.** The vertical stripe of points at a true
band gap of 0 made me think metals caused most of the error. I tested that and
I was wrong. The MAE was 0.168 eV on metals and 0.506 eV on non-metals, and
only 11% of metals were predicted above 0.5 eV. Metals just look prominent
because they make up about half of the dataset. Most of the total error comes
from non-metals.

**Wide-gap materials get underpredicted.** Above about 5 eV, the points fall
below the line. My guess is that random forests average many trees, which pulls
extreme predictions toward the middle, and there aren't many wide-gap
examples to learn from. I didn't test this.

**Rare earths.** Several of my largest errors contained Pr, Dy, or Tb. These
elements have partly filled f-electron shells, which are hard to handle in
DFT and which my composition-only features can't capture. This is a likely
explanation, but I didn't prove it.

**Suspicious labels.** A few of the biggest misses were compounds like
phosphates labeled with a band gap of 0, which surprised me because they're
usually insulators. To see how common this was, I took the oxides, fluorides,
and chlorides with no d- or f-block metals (6,345 compounds) and counted how
many were labeled zero-gap. It was only 3.7%. Some of those could be genuinely
metallic, such as oxygen-poor or mixed-valence compounds, so I don't think bad
labels explain much of the error.

## Feature importance

I measured feature importance two ways, since correlated features can split
credit in the built-in method:

- **Impurity importance** comes from the random forest and measures how much
  each feature reduced error across all the tree splits.
- **Permutation importance** shuffles one feature's values in the test data and measures how much the score drops. A big drop means the model relied on that feature. I ran it on a random 3,000-compound sample of the test set,because the full version ran out of disk space in Colab.

![Impurity importance](TopFeatures.png)
![Permutation importance](PermutationImp.png)

Both methods put the melting point of the most abundant element first, followed by d- and p-valence electron counts. Permutation importance also ranked the highest periodic-table column among the elements fairly high, which fits with oxygen- and halogen-containing compounds tending to be wide-gap insulators. Mean electronegativity landed in the middle, lower than I expected. My guess is that melting point acts as a stand-in for what kind of element dominates the compound (nonmetals like O and F melt low, metals melt higher), but I didn't test that.

## Limitations

- The labels are DFT values, not measurements. DFT can underestimate experimental band gaps, so my model learns to imitate a calculation, which isn't reality.
- My features use only the formula, so materials with the same formula but different crystal structures look identical inside the model.
- I used one train/test split and no tuning, so small differences between models may not mean much.
- Many of the 132 features overlap, so the importance rankings are not definitive.

## Next steps

- Add structure-based features (for example, matminer's structure featurizers) and see whether they beat composition alone.
- Try a two-step model that classifies metal vs. non-metal first, then predicts the gap for non-metals.
- Tune hyperparameters with cross-validation and handle rare-earth compounds separately.

## Running it

1. Get a free API key from materialsproject.org (it's on your Dashboard).
2. Open the notebook in Google Colab.
3. Add the key as a Colab Secret named `MP_API_KEY` (the key icon in the sidebar) and turn on notebook access.
4. Run the cells in order. The download and feature steps take several minutes.

Tools: Python, pandas, scikit-learn, XGBoost, pymatgen, matminer, mp-api, matplotlib.

## References

- Data: Jain, A., Ong, S. P., Hautier, G., Chen, W., Richards, W. D., Dacek, S., ... & Persson, K. A. (2013). Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. *APL Materials, 1*(1), 011002.
- Features: Ward, L., Agrawal, A., Choudhary, A., & Wolverton, C. (2016). A general-purpose machine learning framework for predicting properties of inorganic materials. *npj Computational Materials, 2*(1), 16028.
- Features: Ward, L., Dunn, A., Faghaninia, A., Zimmermann, N. E., Bajaj, S., Wang, Q., ... & Jain, A. (2018). Matminer: An open source toolkit for materials data mining. *Computational Materials Science, 152*, 60-69.
