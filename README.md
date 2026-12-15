# Red Wine Quality Classifier

Predicts whether a red wine is "good" (expert score of 7 or higher) from 11 chemical measurements.

## Methods
KNN, Decision Tree, Bagging, Random Forest, Extra Trees, AdaBoost, and PCA

## Key findings
- Alcohol was the strongest predictor, followed by sulphates and volatile acidity.
- Bagging had the best AUC: 0.955, or 0.931 after removing test wines that duplicated training measurements.
- Accuracy was misleading because only 13.6% of wines are good. KNN was 87% accurate but found only 14 of 65 good wines.

## How to run
Install the libraries with `pip install pandas numpy matplotlib scikit-learn notebook`, then open the notebook and run all cells. Keep the CSV in the same folder.

## Data
Cortez et al. (2009), [Wine Quality, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality), CC BY 4.0. Red wine data only, with column names reformatted.

## Comparison with a local small language model

I also asked a small language model (Qwen2.5-1.5B-Instruct, run locally on a laptop CPU with llama.cpp) to classify the same 480 test wines, using only their measurements written out as text. Its score is the probability it gives to answering "Yes, this wine is good," so it gets a real ROC curve.

| Model | AUC | AUC without duplicates | Good wines found |
|---|---|---|---|
| Bagging | 0.955 | 0.931 | 38 of 65 |
| Random Forest | 0.954 | 0.928 | 33 of 65 |
| Language model, 4-shot | 0.779 | 0.786 | 27 of 65 |
| Language model, zero-shot | 0.546 | 0.598 | 0 of 65 |

- With no examples, the language model called every wine "not good": 86.5% accuracy, but zero good wines found.
- Four labeled examples from the training set raised its AUC to 0.79, still well below the trained ensembles.
- Its AUC did not drop when duplicate wines were removed, because it never trained on the training data.

![ROC curves](fig_roc_slm.png)

To rerun: `pip install llama-cpp-python huggingface-hub`, then `python slm_comparison.py --shots 4`. The first run downloads a 1.1 GB model, and the full run takes about an hour on a laptop CPU.
