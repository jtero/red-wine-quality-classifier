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
