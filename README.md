# Planetary Collision Outcome Prediction

This project explores how machine learning can classify the likely outcome of a collision between planetary bodies. It was developed as a topic project for an ML Sprint competition.

The notebook uses collision properties, such as the bodies' masses, impact geometry, velocities, spin, and composition, to predict one of three outcome labels. This is a supervised classification exercise using a tabular dataset; it is **not** a physics engine or an N-body simulation, and it does not calculate the trajectory or mechanics of a collision from first principles.

## Project contents

| File | Purpose |
| --- | --- |
| `planetary collision dataview (4).ipynb` | Jupyter notebook containing data inspection, visual exploration, feature engineering, and model experiments. |
| `planetary_collision_practice_dataset.csv` | Input data expected by the notebook. This file is not currently included in this repository. |

The notebook is the project's entry point. There is no separate application or command-line prediction script at present.

## Prediction target

The target column is `collision_outcome`. The notebook works with these three labels:

- `accretion_merger`
- `erosion_disruption`
- `hit_and_run`

These are categorical labels supplied by the dataset. The notebook predicts the label; it does not define a physical simulator for producing collision outcomes.

## Input data

The saved notebook output shows 5,000 rows, eight input columns, and one target column. The CSV must be available in the notebook's working directory under the exact filename `planetary_collision_practice_dataset.csv`.

| Column | Description |
| --- | --- |
| `target_mass_earth` | Target body's mass, expressed in Earth-mass units. |
| `projectile_to_target_mass_ratio` | Projectile mass divided by target mass. |
| `impact_parameter` | Dimensionless impact-geometry value. Interpret its exact convention and range using the dataset documentation. |
| `approach_speed_over_mutual_escape_speed` | Approach speed normalized by the bodies' mutual escape speed. |
| `impact_speed_over_mutual_escape_speed` | Impact speed normalized by the bodies' mutual escape speed. |
| `target_spin_fraction_critical` | Target spin expressed relative to a critical spin value; the dataset contains signed values. |
| `water_mass_fraction` | Water fraction for the target body. |
| `target_core_mass_fraction` | Core fraction for the target body. |
| `collision_outcome` | Class label to predict. |

The repository does not include the CSV's source, collection method, or a data dictionary. Confirm the units, definitions, and label-generation process from the dataset provider before interpreting results scientifically.

## Notebook workflow

1. **Load and inspect the data** with pandas: preview rows, inspect column types and shape, and check for missing values and duplicate rows.
2. **Explore patterns** with Matplotlib and Seaborn: outcome counts, feature histograms, numeric box plots, a numeric correlation heatmap, and a speed comparison scatter plot.
3. **Experiment with derived features.** One section creates projectile mass and total collision mass, mass/velocity and spin/impact interactions, log-transformed masses, mantle and dry-mass fractions, an impact-geometry category (`impact_type`), and a high-speed indicator.
4. **Prepare training and test sets.** The main logistic-regression experiment uses an 80/20 split with `random_state=42` and stratification by outcome.
5. **Train classifiers** and compare their predictions with held-out labels.
6. **Evaluate predictions** using accuracy, per-class precision/recall/F1, classification reports, and confusion matrices.

## Models and recorded results

The notebook contains multiple experiments with different features and data splits. The scores below are saved notebook outputs, not a controlled head-to-head benchmark:

| Experiment | Setup | Recorded test result |
| --- | --- | --- |
| Logistic regression | Pipeline with median imputation, standard scaling for numeric inputs, one-hot encoding for categorical inputs, and `LogisticRegression(max_iter=2000)`. Uses the eight original input columns and a stratified 80/20 split. | **93.0% accuracy** on 1,000 test rows. |
| Support vector classifier (SVC) | Scales the inputs using `StandardScaler`, then fits scikit-learn's default `SVC` (RBF kernel). | **95.3% accuracy** in the saved output. This experiment uses a separate, non-stratified 80/20 split. |
| Decision tree | `DecisionTreeClassifier(max_depth=5)` on six selected input columns, with the target label encoded as integers. | **91.8% test accuracy** and **93.825% training accuracy** in the saved output. |
| Random forest | A pipeline is defined with median imputation and a 300-tree `RandomForestClassifier`, balanced class weights, `min_samples_leaf=2`, and `random_state=42`. | The saved notebook does not include a completed fit-and-evaluation result for this model. |

Because these experiments do not all use the same features or split strategy, their scores should not be treated as a definitive model ranking. Accuracy alone can also hide differences in performance between outcome classes; use the per-class metrics and confusion matrix when evaluating a model.

## Technical stack

- **Python** for the notebook runtime
- **Jupyter Notebook** for interactive analysis
- **pandas** and **NumPy** for data loading and numerical/dataframe operations
- **Matplotlib** and **Seaborn** for plots
- **scikit-learn** for train/test splitting, preprocessing, pipelines, classifiers, and evaluation metrics

## Run the notebook

1. Obtain the dataset from its provider and place `planetary_collision_practice_dataset.csv` in the project directory (or update the CSV path in the notebook).
2. Create and activate a virtual environment, then install the libraries:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. Start Jupyter from the project directory:

   ```powershell
   jupyter notebook
   ```

4. Open `planetary collision dataview (4).ipynb`, select the environment's Python kernel, and run the cells in order.

The dataset is not committed with this project, so the notebook's CSV-loading cells will fail until the file is supplied. The project also has no pinned dependency versions; the commands above install the current compatible packages rather than reproducing a specific historical environment.

## Current scope and limitations

- This is a competition/learning prototype, not a validated scientific prediction system.
- The saved notebook includes exploratory cells and several model experiments; it is not yet a single clean, reproducible training pipeline.
- Some later notebook cells depend on variables from earlier experiments. In the saved run, the decision-tree visualization section raises a `NotFittedError`, and the random-forest section defines a model without recording a completed evaluation.
- Results come from single holdout splits. The notebook does not establish performance across cross-validation, independent datasets, or future observations.
- The data file and its provenance are absent from this repository, so the reported metrics cannot be independently reproduced from the repository alone.
- Predictions describe associations learned from this dataset; they should not be interpreted as causal conclusions or as a substitute for physical collision simulations.

## Possible next steps

- Add the dataset (if its license permits) or document a reliable download/source and schema.
- Consolidate preprocessing, splitting, training, and evaluation into one reproducible pipeline.
- Evaluate all candidate models on the same stratified split or with cross-validation, and report per-class metrics.
- Fix and rerun the incomplete decision-tree visualization and random-forest experiments before reporting their results.
- Record package versions and the dataset version used to produce the saved metrics.
