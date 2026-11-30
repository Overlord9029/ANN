import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    classification_report, ConfusionMatrixDisplay,
    confusion_matrix, roc_curve, precision_recall_curve,
    balanced_accuracy_score)
from sklearn.inspection import permutation_importance

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.figsize": (8, 4.5), "figure.dpi": 110})
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 4)

print("TensorFlow:", tf.__version__)
print("Pandas:", pd.__version__)

RANDOM_STATE = 42
DATA_URL = "https://github.com/Overlord9029/ANN/blob/main/diabetes.csv"

TEST_SIZE = 0.20
VAL_SIZE = 0.20                 
MAX_EPOCHS = 120
PATIENCE = 15
ARTIFACT_DIR = Path("ann_diabetes_artifacts")

TARGET = "Outcome"
CLASS_NAMES = ["No diabetes", "Diabetes"]
tf.keras.utils.set_random_seed(RANDOM_STATE)

raw_df = pd.read_csv(DATA_URL)

print("Source:", DATA_URL)
print("Rows and columns:", raw_df.shape)
display(raw_df.head())


expected_columns = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", TARGET]
df = raw_df.copy()
df.columns = df.columns.str.strip()

missing_columns = set(expected_columns) - set(df.columns)
if missing_columns:
    raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

df = df[expected_columns].copy()
for col in expected_columns:
    df[col] = pd.to_numeric(df[col], errors="raise")

if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Outcome must contain only binary labels 0 and 1.")

invalid_zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in invalid_zero_columns:
    df.loc[df[col] == 0, col] = np.nan

print("Dataset shape:", df.shape)
df.info()
display(df.isna().sum().rename("Missing values").to_frame())
display(df.describe().T)


class_counts = df[TARGET].value_counts().sort_index()
class_summary = pd.DataFrame({
    "Class": CLASS_NAMES,
    "Count": [class_counts.get(0, 0), class_counts.get(1, 0)],
    "Percentage": [
        100 * class_counts.get(0, 0) / len(df),
        100 * class_counts.get(1, 0) / len(df)]})
display(class_summary)

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x=TARGET, ax=ax)
ax.set_xticks([0, 1], CLASS_NAMES)
ax.set_xlabel("Observed class")
ax.set_ylabel("Number of records")
ax.set_title("Class distribution")
plt.tight_layout()
plt.show()

X = df.drop(columns=TARGET).copy()
y = df[TARGET].astype("int32").copy()
base_features = X.columns.tolist()

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=VAL_SIZE / (1 - TEST_SIZE),
    stratify=y_dev, random_state=RANDOM_STATE)

split_summary = pd.DataFrame({
    "Rows": [len(y_train), len(y_val), len(y_test)],
    "Share (%)": [
        100 * len(y_train) / len(y),
        100 * len(y_val) / len(y),
        100 * len(y_test) / len(y)],
    "Diabetes positive (%)": [
        100 * y_train.mean(), 100 * y_val.mean(), 100 * y_test.mean()]
}, index=["Training", "Validation", "Test"])
display(split_summary)

assert set(X_train.index).isdisjoint(X_val.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_val.index).isdisjoint(X_test.index)


train_explore = X_train.copy()
train_explore[TARGET] = y_train

train_explore[base_features].hist(figsize=(13, 9), bins=25, edgecolor="black")
plt.suptitle("Training feature distributions", y=1.02)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 4, figsize=(15, 8))
for col, ax in zip(base_features, axes.flat):
    sns.boxplot(data=train_explore, x=TARGET, y=col, ax=ax)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("")
    ax.set_title(col)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(train_explore.corr(numeric_only=True), annot=True, fmt=".2f",
            cmap="coolwarm", center=0, square=True, ax=ax)
ax.set_title("Training-set correlation matrix")
plt.tight_layout()
plt.show()

imputer = SimpleImputer(strategy="median")

X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=base_features, index=X_train.index)
X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=base_features, index=X_val.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=base_features, index=X_test.index)

print("Missing values after imputation:")
display(X_train_imp.isna().sum().to_frame("Training missing values"))
display(pd.DataFrame({
    "Feature": base_features,
    "Training median used": imputer.statistics_}))


def engineer_features(frame):
    engineered = frame.copy()
    engineered["BMI_squared"] = engineered["BMI"] ** 2
    engineered["Age_squared"] = engineered["Age"] ** 2
    engineered["Glucose_BMI_interaction"] = engineered["Glucose"] * engineered["BMI"]
    return engineered

X_train_eng = engineer_features(X_train_imp)
X_val_eng = engineer_features(X_val_imp)
X_test_eng = engineer_features(X_test_imp)
feature_columns = X_train_eng.columns.tolist()

display(X_train_eng.head())
print("Original feature count:", len(base_features))
print("Engineered feature count:", len(feature_columns))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_eng).astype("float32")
X_val_scaled = scaler.transform(X_val_eng).astype("float32")
X_test_scaled = scaler.transform(X_test_eng).astype("float32")

y_train_array = y_train.to_numpy(dtype="float32")
y_val_array = y_val.to_numpy(dtype="float32")
y_test_array = y_test.to_numpy(dtype="int32")

scaling_summary = pd.DataFrame({
    "Training mean before scaling": scaler.mean_,
    "Training std before scaling": scaler.scale_,
    "Mean after scaling": X_train_scaled.mean(axis=0),
    "Std after scaling": X_train_scaled.std(axis=0)
}, index=feature_columns)
display(scaling_summary)
print("Training input shape:", X_train_scaled.shape)


def build_ann(input_dim, hidden_units=(32, 16), learning_rate=0.001,
              dropout_rate=0.0, l2_strength=0.0):
    tf.keras.backend.clear_session()
    model = tf.keras.Sequential(name="diabetes_ann")
    model.add(tf.keras.Input(shape=(input_dim,), name="clinical_features"))

    regularizer = (
        tf.keras.regularizers.l2(l2_strength) if l2_strength > 0 else None)
    for layer_index, units in enumerate(hidden_units, start=1):
        model.add(tf.keras.layers.Dense(
            units, activation="relu", kernel_regularizer=regularizer,
            name=f"hidden_{layer_index}"))
        if dropout_rate > 0:
            model.add(tf.keras.layers.Dropout(dropout_rate))

    model.add(tf.keras.layers.Dense(1, activation="sigmoid", name="diabetes_probability"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")])
    return model

baseline_model = build_ann(
    input_dim=X_train_scaled.shape[1],
    hidden_units=(32, 16),
    learning_rate=0.001)
baseline_model.summary()

classes = np.array([0, 1])
weights = compute_class_weight(
    class_weight="balanced", classes=classes, y=y_train_array.astype(int))
class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
print("Class weights:", class_weight)

tf.keras.utils.set_random_seed(RANDOM_STATE)
baseline_model = build_ann(
    input_dim=X_train_scaled.shape[1],
    hidden_units=(32, 16),
    learning_rate=0.001)
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
baseline_history = baseline_model.fit(
    X_train_scaled, y_train_array,
    validation_data=(X_val_scaled, y_val_array),
    epochs=MAX_EPOCHS,
    batch_size=32,
    class_weight=class_weight,
    callbacks=[early_stopping],
    verbose=0)
baseline_best_epoch = int(np.argmin(baseline_history.history["val_loss"]) + 1)
print("Epochs executed:", len(baseline_history.history["loss"]))
print("Best validation-loss epoch:", baseline_best_epoch)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(baseline_history.history["loss"], label="Training")
axes[0].plot(baseline_history.history["val_loss"], label="Validation")
axes[0].set(title="Binary cross-entropy loss", xlabel="Epoch", ylabel="Loss")
axes[0].legend()

axes[1].plot(baseline_history.history["accuracy"], label="Training")
axes[1].plot(baseline_history.history["val_accuracy"], label="Validation")
axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
axes[1].legend()
fig.suptitle("Baseline ANN learning curves")
plt.tight_layout()
plt.show()

experiments = [
    {"name": "Small / slow", "hidden_units": (16,), "learning_rate": 0.0005,
     "batch_size": 32, "dropout_rate": 0.0},
    {"name": "Baseline", "hidden_units": (32, 16), "learning_rate": 0.001,
     "batch_size": 32, "dropout_rate": 0.0},
    {"name": "Wide / fast", "hidden_units": (64, 32), "learning_rate": 0.003,
     "batch_size": 32, "dropout_rate": 0.0},
    {"name": "Regularized", "hidden_units": (64, 32), "learning_rate": 0.001,
     "batch_size": 16, "dropout_rate": 0.25},
    {"name": "Deeper", "hidden_units": (64, 32, 16), "learning_rate": 0.001,
     "batch_size": 32, "dropout_rate": 0.15},]

experiment_results = []
trained_models = {}
trained_histories = {}

for i, config in enumerate(experiments):
    print(f"Training {i+1}/{len(experiments)}: {config['name']}")
    tf.keras.utils.set_random_seed(RANDOM_STATE + i)

    candidate = build_ann(
        input_dim=X_train_scaled.shape[1],
        hidden_units=config["hidden_units"],
        learning_rate=config["learning_rate"],
        dropout_rate=config["dropout_rate"])
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    history = candidate.fit(
        X_train_scaled, y_train_array,
        validation_data=(X_val_scaled, y_val_array),
        epochs=MAX_EPOCHS,
        batch_size=config["batch_size"],
        class_weight=class_weight,
        callbacks=[callback],
        verbose=0)

    val_prob = candidate.predict(X_val_scaled, verbose=0).ravel()
    val_pred = (val_prob >= 0.5).astype(int)

    experiment_results.append({
        "name": config["name"],
        "hidden_units": str(config["hidden_units"]),
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "dropout": config["dropout_rate"],
        "epochs": len(history.history["loss"]),
        "best_val_loss": float(np.min(history.history["val_loss"])),
        "val_accuracy": accuracy_score(y_val_array, val_pred),
        "val_precision": precision_score(y_val_array, val_pred, zero_division=0),
        "val_recall": recall_score(y_val_array, val_pred, zero_division=0),
        "val_f1": f1_score(y_val_array, val_pred, zero_division=0),
        "val_roc_auc": roc_auc_score(y_val_array, val_prob)})
    trained_models[config["name"]] = candidate
    trained_histories[config["name"]] = history

results_df = pd.DataFrame(experiment_results).sort_values(
    ["val_f1", "val_roc_auc", "best_val_loss"],
    ascending=[False, False, True]
).reset_index(drop=True)
display(results_df)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=results_df, x="name", y="val_f1", color="steelblue", ax=axes[0])
axes[0].set(title="Validation F1-score", xlabel="Configuration", ylabel="F1")
axes[0].tick_params(axis="x", rotation=25)

sns.barplot(data=results_df, x="name", y="val_roc_auc", color="darkorange", ax=axes[1])
axes[1].set(title="Validation ROC-AUC", xlabel="Configuration", ylabel="ROC-AUC")
axes[1].tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 4))
sns.scatterplot(
    data=results_df, x="best_val_loss", y="val_f1",
    size="epochs", hue="learning_rate", sizes=(70, 250), ax=ax)
for _, row in results_df.iterrows():
    ax.annotate(row["name"], (row["best_val_loss"], row["val_f1"]),
                xytext=(5, 5), textcoords="offset points", fontsize=8)
ax.set_title("Validation loss versus positive-class F1")
plt.tight_layout()
plt.show()


best_name = results_df.loc[0, "name"]
best_model = trained_models[best_name]
best_config = next(item for item in experiments if item["name"] == best_name)
best_history = trained_histories[best_name]

print("Selected configuration:", best_name)
print("Configuration:", best_config)
print("Validation F1:", results_df.loc[0, "val_f1"])
print("Validation ROC-AUC:", results_df.loc[0, "val_roc_auc"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(best_history.history["loss"], label="Training")
axes[0].plot(best_history.history["val_loss"], label="Validation")
axes[0].set(title="Selected model: loss", xlabel="Epoch", ylabel="Binary cross-entropy")
axes[0].legend()

axes[1].plot(best_history.history["auc"], label="Training AUC")
axes[1].plot(best_history.history["val_auc"], label="Validation AUC")
axes[1].set(title="Selected model: AUC", xlabel="Epoch", ylabel="AUC")
axes[1].legend()
plt.tight_layout()
plt.show()

dummy_model = DummyClassifier(strategy="most_frequent")
dummy_model.fit(X_train, y_train)

logistic_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE))])
logistic_model.fit(X_train, y_train)

print("Dummy and logistic-regression baselines are trained.")

ann_test_prob = best_model.predict(X_test_scaled, verbose=0).ravel()
ann_test_pred = (ann_test_prob >= 0.5).astype(int)

logistic_test_prob = logistic_model.predict_proba(X_test)[:, 1]
logistic_test_pred = (logistic_test_prob >= 0.5).astype(int)

dummy_test_pred = dummy_model.predict(X_test)

def calculate_metrics(y_true, y_pred, y_prob=None):
    values = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0)}
    if y_prob is not None:
        values["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        values["PR-AUC (Average Precision)"] = average_precision_score(y_true, y_prob)
        values["Log loss"] = log_loss(y_true, y_prob)
    return values

test_comparison = pd.DataFrame({
    "Dummy": calculate_metrics(y_test_array, dummy_test_pred),
    "Logistic regression": calculate_metrics(
        y_test_array, logistic_test_pred, logistic_test_prob
    ),
    "ANN": calculate_metrics(y_test_array, ann_test_pred, ann_test_prob)
}).T
display(test_comparison.round(4))


cm = confusion_matrix(y_test_array, ann_test_pred, labels=[0, 1])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
    cmap="Blues", colorbar=False, ax=axes[0], values_format="d")
axes[0].set_title("Confusion matrix: counts")

cm_normalized = confusion_matrix(
    y_test_array, ann_test_pred, labels=[0, 1], normalize="true")
ConfusionMatrixDisplay(cm_normalized, display_labels=CLASS_NAMES).plot(
    cmap="Blues", colorbar=False, ax=axes[1], values_format=".2f")
axes[1].set_title("Confusion matrix: normalized by actual class")
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")


print(classification_report(
    y_test_array, ann_test_pred,
    labels=[0, 1], target_names=CLASS_NAMES, zero_division=0))

specificity = tn / (tn + fp) if (tn + fp) else 0.0
print(f"Specificity: {specificity:.4f}")

fpr, tpr, roc_thresholds = roc_curve(y_test_array, ann_test_prob)
precision_values, recall_values, pr_thresholds = precision_recall_curve(
    y_test_array, ann_test_prob)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(fpr, tpr, label=f"ANN (AUC = {roc_auc_score(y_test_array, ann_test_prob):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", label="Random classifier")
axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
            title="ROC curve")
axes[0].legend()

axes[1].plot(recall_values, precision_values,
             label=f"ANN (AP = {average_precision_score(y_test_array, ann_test_prob):.3f})")
axes[1].axhline(y_test_array.mean(), linestyle="--", color="black",
                label="Positive-class prevalence")
axes[1].set(xlabel="Recall", ylabel="Precision",
            title="Precision-recall curve", xlim=(0, 1), ylim=(0, 1.05))
axes[1].legend()
plt.tight_layout()
plt.show()

val_prob_selected = best_model.predict(X_val_scaled, verbose=0).ravel()
thresholds = np.arange(0.20, 0.81, 0.05)

threshold_rows = []
for threshold in thresholds:
    val_pred_threshold = (val_prob_selected >= threshold).astype(int)
    threshold_rows.append({
        "Threshold": threshold,
        "Precision": precision_score(y_val_array, val_pred_threshold, zero_division=0),
        "Recall": recall_score(y_val_array, val_pred_threshold, zero_division=0),
        "F1": f1_score(y_val_array, val_pred_threshold, zero_division=0)})
threshold_df = pd.DataFrame(threshold_rows)
display(threshold_df.round(3))

fig, ax = plt.subplots(figsize=(8, 4.5))
for metric in ["Precision", "Recall", "F1"]:
    ax.plot(threshold_df["Threshold"], threshold_df[metric], marker="o", label=metric)
ax.axvline(0.5, linestyle="--", color="gray", label="Default threshold")
ax.set(xlabel="Decision threshold", ylabel="Validation score",
       title="Validation metrics versus decision threshold", ylim=(0, 1.05))
ax.legend()
plt.tight_layout()
plt.show()

best_threshold = float(
    threshold_df.loc[threshold_df["F1"].idxmax(), "Threshold"])
test_pred_tuned = (ann_test_prob >= best_threshold).astype(int)

print("Validation-selected threshold:", best_threshold)
print("Test metrics at threshold 0.5:")
display(pd.Series(calculate_metrics(y_test_array, ann_test_pred, ann_test_prob)))
print("Test metrics at validation-selected threshold:")
display(pd.Series(calculate_metrics(y_test_array, test_pred_tuned, ann_test_prob)))

ConfusionMatrixDisplay.from_predictions(
    y_test_array, test_pred_tuned, display_labels=CLASS_NAMES,
    cmap="Purples", colorbar=False)
plt.title(f"Test confusion matrix at threshold {best_threshold:.2f}")
plt.tight_layout()
plt.show()


def ann_positive_f1(estimator, X_array, y_true):
    probabilities = estimator.predict(X_array, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    return f1_score(y_true, predictions, zero_division=0)

rng = np.random.default_rng(RANDOM_STATE)
permutation_scores = []
baseline_f1 = ann_positive_f1(best_model, X_test_scaled, y_test_array)

for j, feature in enumerate(feature_columns):
    score_drops = []
    for repeat in range(10):
        permuted = X_test_scaled.copy()
        permuted[:, j] = rng.permutation(permuted[:, j])
        permuted_f1 = ann_positive_f1(best_model, permuted, y_test_array)
        score_drops.append(baseline_f1 - permuted_f1)
    permutation_scores.append({
        "Feature": feature,
        "Mean F1 decrease": np.mean(score_drops),
        "Std": np.std(score_drops)})

importance_df = pd.DataFrame(permutation_scores).sort_values(
    "Mean F1 decrease", ascending=False)
display(importance_df)

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=importance_df, x="Mean F1 decrease", y="Feature",
            color="steelblue", ax=ax)
ax.set_title("Permutation importance on the test set")
plt.tight_layout()
plt.show()


prediction_review = X_test.copy()
prediction_review["Actual"] = y_test_array
prediction_review["Predicted"] = ann_test_pred
prediction_review["Predicted probability (diabetes)"] = ann_test_prob
prediction_review["Correct"] = prediction_review["Actual"] == prediction_review["Predicted"]
prediction_review["Confidence"] = np.maximum(ann_test_prob, 1 - ann_test_prob)

display(prediction_review.sort_values(
    ["Correct", "Confidence"], ascending=[True, False]
).head(12))

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
best_model.save(ARTIFACT_DIR / "diabetes_ann.keras")

import joblib
joblib.dump(imputer, ARTIFACT_DIR / "median_imputer.joblib")
joblib.dump(scaler, ARTIFACT_DIR / "standard_scaler.joblib")

metadata = {
    "data_url": DATA_URL,
    "target": TARGET,
    "class_names": CLASS_NAMES,
    "base_features": base_features,
    "engineered_features": feature_columns,
    "selected_configuration": best_config,
    "decision_threshold_default": 0.5,
    "validation_selected_threshold": best_threshold,
    "random_state": RANDOM_STATE,
    "tensorflow_version": tf.__version__}
(ARTIFACT_DIR / "metadata.json").write_text(
    json.dumps(metadata, indent=2), encoding="utf-8")
print("Saved artifacts to:", ARTIFACT_DIR.resolve())


loaded_model = tf.keras.models.load_model(ARTIFACT_DIR / "diabetes_ann.keras")
loaded_imputer = joblib.load(ARTIFACT_DIR / "median_imputer.joblib")
loaded_scaler = joblib.load(ARTIFACT_DIR / "standard_scaler.joblib")

sample_raw = X_test.iloc[[0]].copy()
sample_imputed = pd.DataFrame(
    loaded_imputer.transform(sample_raw),
    columns=base_features,
    index=sample_raw.index)
sample_engineered = engineer_features(sample_imputed)
sample_scaled = loaded_scaler.transform(sample_engineered).astype("float32")

original_probability = float(best_model.predict(sample_scaled, verbose=0)[0, 0])
reloaded_probability = float(loaded_model.predict(sample_scaled, verbose=0)[0, 0])

print("Original model probability:", original_probability)
print("Reloaded model probability:", reloaded_probability)
assert np.isclose(original_probability, reloaded_probability, atol=1e-6)
print("Verification passed.")

