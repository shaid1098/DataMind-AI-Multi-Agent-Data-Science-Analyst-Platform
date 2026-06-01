import pandas as pd
import numpy as np
import traceback
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, precision_score, recall_score

class PredictionAgent:
    """
    Handles training Machine Learning models (Regression and Classification) 
    using pandas DataFrames and scikit-learn, generating test metrics and 
    providing a framework for instant predictions.
    """
    def __init__(self):
        self.name = "Prediction Agent"
        self.trained_models = {} # Store trained pipelines: session_id -> pipeline info

    def train_model(self, session_id: str, df: pd.DataFrame, target_col: str, feature_cols: list, model_type: str = "random_forest") -> dict:
        """
        Dynamically trains a model on specified features to predict target_col.
        Saves the resulting model and encoder specifications in memory.
        """
        if target_col not in df.columns:
            return {"error": f"Target column '{target_col}' not found."}
        
        # Verify feature columns
        valid_features = [col for col in feature_cols if col in df.columns and col != target_col]
        if not valid_features:
            return {"error": "No valid feature columns provided."}

        try:
            # Step 1: Subset and drop complete NaNs in target
            df_subset = df[[target_col] + valid_features].dropna(subset=[target_col]).copy()
            if len(df_subset) < 10:
                return {"error": "Not enough data points after removing empty values (minimum 10 rows required)."}

            # Step 2: Separate features and target
            X_raw = df_subset[valid_features].copy()
            y_raw = df_subset[target_col].copy()

            # Replace inf/-inf in features with NaN, then handle
            X_raw = X_raw.replace([np.inf, -np.inf], np.nan)

            # Step 3: Determine task type (Regression vs Classification)
            # If target is non-numeric, or numeric but has very few unique values (<10 and <10% of total rows)
            is_classification = False
            unique_targets = y_raw.nunique()
            if not np.issubdtype(y_raw.dtype, np.number) or (unique_targets <= 10 and unique_targets / len(y_raw) < 0.15):
                is_classification = True
                # Convert target to string categories for classification to be safe
                y_raw = y_raw.astype(str)

            # Step 4: Preprocessing (Numerical Imputation & Categorical One-Hot Encoding)
            # Find numerical and categorical columns in features
            num_cols = list(X_raw.select_dtypes(include=[np.number]).columns)
            cat_cols = list(X_raw.select_dtypes(exclude=[np.number]).columns)

            # Impute numericals with mean
            X_clean = X_raw.copy()
            impute_values = {}
            for col in num_cols:
                mean_val = float(X_clean[col].mean()) if not np.isnan(X_clean[col].mean()) else 0.0
                X_clean[col] = X_clean[col].fillna(mean_val)
                impute_values[col] = mean_val

            for col in cat_cols:
                X_clean[col] = X_clean[col].fillna("Missing").astype(str)

            # One-hot encode categorical features (using pandas get_dummies)
            if cat_cols:
                X_encoded = pd.get_dummies(X_clean, columns=cat_cols, drop_first=False)
            else:
                X_encoded = X_clean.copy()

            # Record model schema columns for inference alignment
            feature_schema_columns = list(X_encoded.columns)
            
            # Step 5: Train / Test Split
            X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_raw, test_size=0.2, random_state=42)

            # Step 6: Instantiating the estimator
            model_type = model_type.lower()
            if is_classification:
                if model_type == "linear" or model_type == "logistic":
                    model = LogisticRegression(max_iter=1000, random_state=42)
                    model_name = "Logistic Regression"
                elif model_type == "decision_tree":
                    model = DecisionTreeClassifier(max_depth=5, random_state=42)
                    model_name = "Decision Tree Classifier"
                else:
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model_name = "Random Forest Classifier"
            else:
                if model_type == "linear":
                    model = LinearRegression()
                    model_name = "Linear Regression"
                elif model_type == "decision_tree":
                    model = DecisionTreeRegressor(max_depth=5, random_state=42)
                    model_name = "Decision Tree Regressor"
                else:
                    model = RandomForestRegressor(n_estimators=100, random_state=42)
                    model_name = "Random Forest Regressor"

            # Step 7: Train the Model
            model.fit(X_train, y_train)

            # Step 8: Evaluate the Model
            y_pred = model.predict(X_test)
            metrics = {}

            if is_classification:
                metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
                metrics["f1"] = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
                metrics["precision"] = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
                metrics["recall"] = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
            else:
                r2_val = r2_score(y_test, y_pred)
                mse_val = mean_squared_error(y_test, y_pred)
                rmse_val = np.sqrt(mse_val)
                # Guard against NaN/inf in metrics (causes JSON serialization failure = "Failed to fetch")
                metrics["r2"] = float(r2_val) if np.isfinite(r2_val) else 0.0
                metrics["mse"] = float(mse_val) if np.isfinite(mse_val) else 0.0
                metrics["rmse"] = float(rmse_val) if np.isfinite(rmse_val) else 0.0

            # Store the trained state for online inference
            self.trained_models[session_id] = {
                "model": model,
                "model_name": model_name,
                "is_classification": is_classification,
                "target_column": target_col,
                "feature_columns": valid_features,
                "categorical_columns": cat_cols,
                "numerical_columns": num_cols,
                "feature_schema_columns": feature_schema_columns,
                "impute_values": impute_values,
                "metrics": metrics
            }

            # Prepare the user-friendly features list for inference forms in front-end
            features_meta = []
            for col in valid_features:
                if col in num_cols:
                    col_min = X_raw[col].min()
                    col_max = X_raw[col].max()
                    col_median = X_raw[col].median()
                    features_meta.append({
                        "name": col,
                        "type": "numeric",
                        "min": float(col_min) if np.isfinite(col_min) else 0.0,
                        "max": float(col_max) if np.isfinite(col_max) else 100.0,
                        "default": float(col_median) if np.isfinite(col_median) else 0.0
                    })
                else:
                    # Provide list of top unique categories for dropdown inputs
                    cats = list(X_raw[col].dropna().unique())[:25]
                    features_meta.append({
                        "name": col,
                        "type": "categorical",
                        "categories": [str(c) for c in cats],
                        "default": str(cats[0]) if cats else "Unknown"
                    })

            return {
                "success": True,
                "model_name": model_name,
                "is_classification": is_classification,
                "target_column": target_col,
                "metrics": metrics,
                "features_meta": features_meta
            }

        except Exception as e:
            traceback.print_exc()
            return {"error": f"Failed to train ML model: {str(e)}"}

    def run_inference(self, session_id: str, input_data: dict) -> dict:
        """
        Runs real-time inference on a cached trained model.
        """
        if session_id not in self.trained_models:
            return {"error": "No trained model found for this session. Please train a model first."}

        model_info = self.trained_models[session_id]
        model = model_info["model"]
        is_classification = model_info["is_classification"]
        feature_columns = model_info["feature_columns"]
        cat_cols = model_info["categorical_columns"]
        num_cols = model_info["numerical_columns"]
        feature_schema_columns = model_info["feature_schema_columns"]
        impute_values = model_info["impute_values"]

        try:
            # 1. Standardize numerical inputs, apply mean imputations if values are empty
            raw_row = {}
            for col in feature_columns:
                val = input_data.get(col)
                if col in num_cols:
                    if val is None or val == "":
                        raw_row[col] = impute_values.get(col, 0.0)
                    else:
                        raw_row[col] = float(val)
                else:
                    raw_row[col] = str(val) if val is not None else "Missing"

            # 2. Form dummy columns matching training columns
            single_df = pd.DataFrame([raw_row])
            if cat_cols:
                single_encoded = pd.get_dummies(single_df, columns=cat_cols, drop_first=False)
            else:
                single_encoded = single_df.copy()

            # 3. Align Columns with the training schema, filling missing dummy columns with 0
            final_df = pd.DataFrame(0, index=[0], columns=feature_schema_columns)
            for col in feature_schema_columns:
                if col in single_encoded.columns:
                    final_df[col] = single_encoded[col].iloc[0]

            # 4. Predict!
            prediction = model.predict(final_df)[0]
            
            # Formulate response
            if is_classification:
                # If supported, retrieve class probabilities
                result = {"prediction": str(prediction)}
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(final_df)[0]
                    classes = model.classes_
                    prob_dict = {str(classes[i]): float(probs[i]) for i in range(len(classes))}
                    result["probabilities"] = prob_dict
            else:
                result = {"prediction": float(prediction)}

            return result
        except Exception as e:
            return {"error": f"Inference failed: {str(e)}"}
