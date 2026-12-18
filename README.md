# Raisin Variety Classification Using Machine Learning

End-to-end Machine Learning project classifying Turkish raisin grains into **Besni** and **Kecimen** varieties using seven morphological features extracted from computer vision images.

**Author:** Adel Muyini

---

## 1. Overview

Manual sorting of raisin varieties is slow and prone to human error, directly affecting batch grading and pricing. Because individual grain measurements overlap between varieties, rule-based thresholds fail on medium-sized grains. This project builds and evaluates a reproducible **scikit-learn** workflow covering:

- Data quality & geometric validity checks (`900` samples, `0` missing values, `0` duplicates, `0` invalid measurements)
- Exploratory Data Analysis (EDA) and IQR outlier inspection (`105` legitimate extreme-sized grains retained)
- Leak-free `StandardScaler` (`Z-score`) preprocessing inside `Pipeline` with an `80/20` stratified split
- Supervised classification comparing **Logistic Regression**, **KNN (`k=5`)**, and **Random Forest (`100` trees)** across test metrics and **5-Fold Stratified Cross-Validation**
- Unsupervised **K-Means (`K=2`)** clustering and **2D PCA** (`89.79%` explained variance) to analyze natural unlabeled structure
- Responsible ML considerations (training-serving skew, monitoring, and human oversight on borderline predictions near `50%`)

---

## 2. Dataset

- **Source:** [UCI Machine Learning Repository – Raisin Dataset (ID 850)](https://archive.ics.uci.edu/dataset/850/raisin)
- **Reference:** Cinar, I., Koklu, M., & Tasdemir, S. (2020). *Classification of Raisin Grains Using Machine Vision and Artificial Intelligence Methods.* Gazi Journal of Engineering Sciences, 6(3), 200–209.
- **Samples:** `900` grains (`450` Besni, `450` Kecimen — balanced `50/50`)
- **Features (`7` numerical):** `Area`, `MajorAxisLength`, `MinorAxisLength`, `Eccentricity`, `ConvexArea`, `Extent`, `Perimeter`
- **Target:** `Class` (`Besni` or `Kecimen`)

---

## 3. Supervised Classification Results

All models were trained on the same `720` training samples and evaluated on the same `180` test samples (`Kecimen` = positive class):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC AUC | 5-Fold CV Accuracy | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** *(Selected)* | **88.89%** | **0.8938** | **0.8889** | **0.8885** | 0.9185 | **0.869 ± 0.017** | **15** | 5 |
| Random Forest (`100` trees) | 86.67% | 0.8758 | 0.8667 | 0.8659 | **0.9211** | 0.854 ± 0.018 | 19 | 5 |
| KNN (`k = 5`) | 86.11% | 0.8714 | 0.8611 | 0.8601 | 0.8996 | 0.849 ± 0.016 | 20 | 5 |

**Key Takeaway:** Non-linear classifiers did not outperform **Logistic Regression**, showing that the decision boundary in these 7 morphological features is largely linear. Logistic Regression achieved the highest Macro F1, fewest false positives (`15`), fastest inference, and clearest interpretability via feature coefficients.

---

## 4. Unsupervised Analysis (K-Means & PCA)

Removing `Class` and testing `K = 2..8` yielded the highest **Silhouette Score (`0.4411`) at `K = 2`**. Projecting onto 2 principal components (**`89.79%` explained variance**) and comparing against true labels (`ARI = 0.2862`, `Purity = 76.78%`) revealed:

- **Cluster 1 (`251` grains):** `246` Besni, `5` Kecimen — large grains (mean `Area ≈ 139,000` px)
- **Cluster 0 (`649` grains):** `204` Besni, `445` Kecimen — small and medium-sized grains (mean `Area ≈ 68,000` px)

Without labels, K-Means partitions grains primarily by **overall size** rather than exact variety because medium-sized Besni grains overlap with Kecimen.

---

## 5. Project Structure & How to Run

```text
├── Raisin_Variety_Classification.ipynb   # Full notebook (EDA, Supervised, Unsupervised)
├── Raisin_Dataset.xlsx                   # UCI Raisin Dataset (900 samples)
├── requirements.txt                      # Python dependencies
└── README.md
```

```bash
pip install -r requirements.txt
jupyter notebook Raisin_Variety_Classification.ipynb
```
