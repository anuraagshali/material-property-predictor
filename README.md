# Predicting Band Gaps from Chemical Formulas

I'm a NanoEngineering student at UC San Diego. I built this to learn how machine learning is used in materials research, and wanted to start with something I've learned about, so I'm using band gap prediction.

The model takes a chemical formula and predicts the material's band gap
(in eV) as calculated by DFT. I trained it on about 67,000 compounds from
the Materials Project and used matminer to turn each formula into 132
numbers (things like average electronegativity and number of valence
electrons).

## Results

| Model | MAE (eV) | R² |
|---|---|---|
| Guess the average | 1.379 | 0.000 |
| Random forest | 0.344 | 0.868 |
| XGBoost | 0.379 | 0.860 |

The random forest cut the error by about 75% compared to just guessing the
average. I didn't tune either model, so the small gap between random forest
and XGBoost doesn't tell me much.

One thing I was careful about: the Materials Project has many entries with
the same formula but different crystal structures. If one lands in the
training set and another in the test set, the model has basically seen the
answer. So I split the data by formula instead of randomly.

![Predicted vs actual](ParityPlot.png)

## What I found

About half the dataset (48%) are metals with a band gap of exactly 0. I
expected those to cause most of the error, but they didn't. The model did
fine on metals (MAE 0.17 eV) and worse on non-metals (MAE 0.51 eV).

The model also underpredicts materials with very large band gaps (above
about 5 eV), probably because there aren't many of them to learn from. Some
of the worst misses were rare-earth compounds (Pr, Dy, Tb), which makes
sense because f-electrons are hard to capture from composition alone.

A few of the biggest errors were phosphates and fluorides labeled with a
band gap of 0, which looked suspicious since those are usually insulators.
I checked and only 3.7% of oxides, fluorides, and chlorides without d- or
f-block metals had a zero label, and some of those could be real metals, so
I don't think bad labels explain much of the error.

For feature importance I used two methods and they mostly agreed. The
melting point of the most abundant element came out on top, followed by
d- and p-electron counts. I'd guess melting point acts as a stand-in for
what kind of element dominates the compound, but I didn't test that.

![Permutation importance](PermutationImp.png)

## Limitations

- The labels are DFT band gaps, which tend to underestimate real ones, so
  the model learns to imitate a calculation.
- Composition-only features ignore crystal structure.
- I used one train/test split and didn't tune hyperparameters.

## Next steps

I'd like to try adding structure-based features, and a two-step model that
first classifies metal vs. non-metal and then predicts the gap.

## Running it

Open the notebook in Google Colab, get a free API key from
materialsproject.org, and save it as a Colab secret named `MP_API_KEY`.
Then run the cells in order. The data download and feature step take a few
minutes.

Data: Materials Project (Jain et al., APL Materials, 2013).
Features: matminer (Ward et al., Computational Materials Science, 2018).
