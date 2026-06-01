import pandas as pd
import numpy as np

class AnalysisAgent:
    """
    Responsible for descriptive statistics, correlations, group aggregations, and outlier detection.
    """
    def __init__(self):
        self.name = "Analysis Agent"

    def get_descriptive_stats(self, df: pd.DataFrame) -> dict:
        """
        Gets descriptive statistics for numerical columns and basic value counts for categorical ones.
        """
        stats = {}
        
        # Numeric statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_stats = {}
        for col in numeric_cols:
            col_stats = df[col].describe()
            numeric_stats[col] = {
                "count": int(col_stats["count"]),
                "mean": float(col_stats["mean"]) if not np.isnan(col_stats["mean"]) else None,
                "std": float(col_stats["std"]) if not np.isnan(col_stats["std"]) else None,
                "min": float(col_stats["min"]) if not np.isnan(col_stats["min"]) else None,
                "25%": float(col_stats["25%"]) if not np.isnan(col_stats["25%"]) else None,
                "50%": float(col_stats["50%"]) if not np.isnan(col_stats["50%"]) else None,
                "75%": float(col_stats["75%"]) if not np.isnan(col_stats["75%"]) else None,
                "max": float(col_stats["max"]) if not np.isnan(col_stats["max"]) else None,
            }
        stats["numeric"] = numeric_stats

        # Categorical summaries
        cat_cols = df.select_dtypes(exclude=[np.number]).columns
        categorical_stats = {}
        for col in cat_cols:
            val_counts = df[col].value_counts().head(10).to_dict()
            categorical_stats[col] = {
                "unique_count": int(df[col].nunique()),
                "top_values": {str(k): int(v) for k, v in val_counts.items()}
            }
        stats["categorical"] = categorical_stats

        return stats

    def get_correlations(self, df: pd.DataFrame) -> dict:
        """
        Computes Pearson correlation coefficients for all numerical columns.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.empty or len(numeric_df.columns) < 2:
            return {"matrix": {}, "top_correlations": []}

        # Handle NaNs / Inf before calculating correlation
        clean_df = numeric_df.replace([np.inf, -np.inf], np.nan).dropna()
        if clean_df.empty or len(clean_df.columns) < 2:
            # Fall back to standard correlation if dropping rows makes it empty
            clean_df = numeric_df.fillna(0)

        corr_matrix = clean_df.corr().round(4).to_dict()
        
        # Extract pairs of high correlations
        top_correlations = []
        cols = list(corr_matrix.keys())
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c1, c2 = cols[i], cols[j]
                val = corr_matrix[c1][c2]
                if not np.isnan(val):
                    top_correlations.append({
                        "col1": c1,
                        "col2": c2,
                        "coefficient": float(val),
                        "abs_coef": abs(float(val))
                    })
        
        # Sort by absolute strength
        top_correlations = sorted(top_correlations, key=lambda x: x["abs_coef"], reverse=True)

        return {
            "matrix": corr_matrix,
            "top_correlations": top_correlations[:15] # Top 15 correlations
        }

    def detect_outliers(self, df: pd.DataFrame, columns: list = None) -> dict:
        """
        Detects outliers in numeric columns using the Interquartile Range (IQR) method.
        """
        numeric_cols = columns if columns else list(df.select_dtypes(include=[np.number]).columns)
        outliers_report = {}

        for col in numeric_cols:
            if col not in df.columns:
                continue
            
            series = df[col].dropna()
            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers_mask = (series < lower_bound) | (series > upper_bound)
            outliers_count = int(outliers_mask.sum())
            pct_outliers = round((outliers_count / len(df)) * 100, 2) if len(df) > 0 else 0

            outliers_report[col] = {
                "outliers_count": outliers_count,
                "percentage": pct_outliers,
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "q1": float(q1),
                "q3": float(q3)
            }

        return outliers_report

    def aggregate_data(self, df: pd.DataFrame, groupby_col: str, agg_col: str, func: str = "mean") -> dict:
        """
        Performs custom SQL-like aggregations on the dataframe.
        E.g. Group by category, average of sales.
        """
        if groupby_col not in df.columns or agg_col not in df.columns:
            return {"error": "Invalid columns specified."}

        # Apply aggregation
        try:
            grouped = df.groupby(groupby_col)[agg_col].agg(func).reset_index()
            # Sort for cleanliness
            grouped = grouped.sort_values(by=agg_col, ascending=False).head(20)
            
            # Format numbers to be JSON clean
            grouped[agg_col] = grouped[agg_col].replace([np.inf, -np.inf, np.nan], None)
            
            return {
                "groupby_column": groupby_col,
                "agg_column": agg_col,
                "aggregation_function": func,
                "data": grouped.to_dict(orient="records")
            }
        except Exception as e:
            return {"error": f"Failed to aggregate: {str(e)}"}
