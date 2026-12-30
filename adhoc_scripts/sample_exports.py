#SAVING EXPORTS FOR UPSAMPLED DATASET FOR VISUALIZATIONS. 

## 0. saving the reduced datasets (train, validation, test) to CSV files for later use in visualizations
base_path = "/home/vanel/portfolio/projects/github/machine-learning-model-studies/rare-event-prediction/data"

# 1. Save reduced training set (unstandardized, 74 features + target)
(
    pd.DataFrame(X_train, columns=df_reduced.columns)
    .assign(**{"Bankrupt?": Y_train})
    .to_csv(f"{base_path}/train_reduced.csv", index=False)
)

# 2. Save reduced validation set (unstandardized, 74 features + target)
(
    pd.DataFrame(X_val, columns=df_reduced.columns)
    .assign(**{"Bankrupt?": Y_val})
    .to_csv(f"{base_path}/val_reduced.csv", index=False)
)

# 3. Save reduced test set (unstandardized, 74 features + target)
(
    pd.DataFrame(X_test, columns=df_reduced.columns)
    .assign(**{"Bankrupt?": Y_test})
    .to_csv(f"{base_path}/test_reduced.csv", index=False)
)

#----- 1. Save X_train_upsampled and Y_train_upsampled to CSV files for later use in visualizations
# # Save X_train_upsampled with the 74 remaining feature names
pd.DataFrame(X_train_upsampled, columns=df_reduced.columns).to_csv(
    "/home/vanel/portfolio/projects/github/machine-learning-model-studies/rare-event-prediction/data/X_train_upsampled.csv",
    index=False
)

# Save Y_train_upsampled with the exact target column name
pd.DataFrame(Y_train_upsampled, columns=["Bankrupt?"]).to_csv(
    "/home/vanel/portfolio/projects/github/machine-learning-model-studies/rare-event-prediction/data/Y_train_upsampled.csv",
    index=False
)

# 2. SAVE UPSAMPLED RECORDS TOGETHER STANDARDIZED CSV FILE FOR LATER USE IN VISUALIZATIONS
# Combine X_train_upsampled (74 features) and Y_train_upsampled (target) into one CSV
(
    pd.DataFrame(X_train_upsampled, columns=df_reduced.columns)
    .assign(**{"Bankrupt?": Y_train_upsampled})
    .to_csv(
        "/home/vanel/portfolio/projects/github/machine-learning-model-studies/rare-event-prediction/data/train_upsampled.csv",
        index=False
    )
)

#SAVE UPSAMPLED RECORDS TOGETHER UNSTANDARDIZED CSV FILE FOR LATER USE IN VISUALIZATIONS
(
    pd.DataFrame(scaler.inverse_transform(X_train_upsampled), columns=df_reduced.columns)
    .assign(**{"Bankrupt?": Y_train_upsampled})
    .to_csv(
        "/home/vanel/portfolio/projects/github/machine-learning-model-studies/rare-event-prediction/data/train_upsampled_unscaled.csv",
        index=False
    )
)



## SAVE MODEL PREDICTIONS FOR LATER IN VISUALIZATIONS AND ERROR ANALYSIS
import numpy as np

import os
import numpy as np
import pandas as pd

pred_dir = "/home/vanel/portfolio/projects/github/machine-learning-model-studies/rare-event-prediction/predictions"
os.makedirs(pred_dir, exist_ok=True)

models = {
    "logreg_baseline": logreg,
    "logreg_upsampled": logreg_upsampling,
    "logreg_smote": logreg_smote,
    "logreg_adasyn": logreg_adasyn
}

# Unstandardized validation features (74 columns) for human-readable error inspection
X_val_unscaled_df = pd.DataFrame(X_val, columns=df_reduced.columns)

for name, model in models.items():
    preds = model.predict(X_val_std)
    probs = model.predict_proba(X_val_std)[:, 1]
    
    error_type = np.select(
        [
            (Y_val == 1) & (preds == 1),
            (Y_val == 0) & (preds == 0),
            (Y_val == 0) & (preds == 1),
            (Y_val == 1) & (preds == 0),
        ],
        ["TP", "TN", "FP", "FN"],
        default="Unknown"
    )
    
    results_df = pd.DataFrame({
        "actual": Y_val,
        "predicted_class": preds,
        "predicted_prob": probs,
        "is_wrong": Y_val != preds,
        "error_type": error_type
    })
    
    # Combine prediction summary columns with unscaled feature values
    pd.concat([results_df, X_val_unscaled_df], axis=1).to_csv(
        f"{pred_dir}/{name}_val_predictions.csv",
        index=False
    )
    print(f"Saved: {name}_val_predictions.csv")
