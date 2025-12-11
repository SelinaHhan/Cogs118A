import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo 
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# fetch bank dataset 
bank_marketing = fetch_ucirepo(id=222) 
  
# data (as pandas dataframes) 
X_bank = bank_marketing.data.features 
y_bank = bank_marketing.data.targets.iloc[:, 0]
print("Bank Marketing:", X_bank.shape, y_bank.shape)
# metadata 
#print(bank_marketing.metadata) 
  
# variable information 
#print(bank_marketing.variables)
  
# fetch breast_c dataset 
breast_cancer_wisconsin_diagnostic = fetch_ucirepo(id=17) 
  
# data (as pandas dataframes) 
X_breast = breast_cancer_wisconsin_diagnostic.data.features 
y_breast = breast_cancer_wisconsin_diagnostic.data.targets.iloc[:, 0]
print("Breast Cancer Wisconsin Diagnostic:", X_breast.shape, y_breast.shape)
# metadata 
#print(breast_cancer_wisconsin_diagnostic.metadata) 
  
# variable information 
#print(breast_cancer_wisconsin_diagnostic.variables) 

# fetch wine dataset 
wine = fetch_ucirepo(id=109) 
  
# data (as pandas dataframes) 
X_wine= wine.data.features 
y_wine= wine.data.targets.iloc[:, 0]
print("Wine:", X_wine.shape, y_wine.shape)
# metadata 
#print(wine.metadata) 

#preprocessing
cat_cols_bank = X_bank.select_dtypes(include=["object", "category"]).columns
num_cols_bank = X_bank.columns.difference(cat_cols_bank)

preprocess_bank = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols_bank),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_bank),
    ]
)

log_reg = LogisticRegression(max_iter=1000)
svm = SVC(kernel="rbf")
rf = RandomForestClassifier(n_jobs=-1)

models = {
    "logreg": (
        log_reg,
        {
            "clf__C": [0.01, 0.1, 1, 10, 100],
        },
    ),
    "svm_rbf": (
        svm,
        {
            "clf__C": [0.1, 1, 10, 100],
            "clf__gamma": [0.01, 0.1, 1.0],
        },
    ),
    "random_forest": (
        rf,
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [None, 5, 10, 20],
            "clf__max_features": ["sqrt", "log2"],
            "clf__min_samples_leaf": [1, 2, 5],
        },
    ),
}

datasets = {
    "bank": (X_bank, y_bank, "bank"),
    "breast_cancer": (X_breast, y_breast, "numeric"),
    "wine": (X_wine, y_wine, "numeric"),
}

train_sizes = [0.2, 0.5, 0.8]  
n_trials = 3      

results = [] 

# main loop
for ds_name, (X, y, kind) in datasets.items():
    for clf_name, (base_clf, param_grid) in models.items():
        for train_size in train_sizes:
            for trial in range(1, n_trials + 1):

                # choose the right preprocessor
                if kind == "bank":
                    preprocessor = preprocess_bank
                    pipe = Pipeline([
                        ("preprocess", preprocessor),
                        ("clf", base_clf)
                    ])
                else:
                    pipe = Pipeline([
                        ("scaler", StandardScaler()),
                        ("clf", base_clf)
                    ])

                
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y,
                    train_size=train_size,
                    stratify=y,
                    random_state=trial,  
                )

              
                grid = GridSearchCV(
                    pipe,
                    param_grid=param_grid,
                    cv=5,
                    scoring="accuracy",
                    n_jobs=-1,
                )

                grid.fit(X_train, y_train)

                best_model = grid.best_estimator_
                train_acc = best_model.score(X_train, y_train)
                test_acc = best_model.score(X_test, y_test)
                val_acc = grid.best_score_     

                results.append({
                    "dataset": ds_name,
                    "classifier": clf_name,
                    "train_size": train_size,
                    "trial": trial,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                    "test_acc": test_acc,
                    "best_params": grid.best_params_,
                })

                print(
                    f"{ds_name} | {clf_name} | train_size={train_size} | "
                    f"trial={trial} | train={train_acc:.3f} | "
                    f"val={val_acc:.3f} | test={test_acc:.3f}"
                )

results_df = pd.DataFrame(results)
results_df.to_csv("raw_results.csv", index=False)

# average over trials
summary = (
    results_df
    .groupby(["dataset", "classifier", "train_size"], as_index=False)
    .agg(
        mean_train_acc=("train_acc", "mean"),
        mean_val_acc=("val_acc", "mean"),
        mean_test_acc=("test_acc", "mean"),
    )
)

#summary.to_csv("summary_results.csv", index=False)
print("\n=== Summary over 3 trials ===")
print(summary)
