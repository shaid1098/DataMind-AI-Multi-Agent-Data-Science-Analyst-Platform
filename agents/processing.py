import pandas as pd
import numpy as np

class DataProcessingAgent:
    """
    Responsible for checking data shapes, schemas, and executing cleaning operations.
    """
    def __init__(self):
        self.name = "Data Processing Agent"

    def get_summary(self, df: pd.DataFrame) -> dict:
        """
        Generates a comprehensive summary of the dataset.
        """
        total_rows = len(df)
        total_cols = len(df.columns)
        
        columns_info = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            missing = int(df[col].isnull().sum())
            missing_pct = round((missing / total_rows) * 100, 2) if total_rows > 0 else 0
            unique_count = int(df[col].nunique())
            
            # Identify high level type
            if np.issubdtype(df[col].dtype, np.number):
                col_type = "Numeric"
            elif isinstance(df[col].dtype, pd.DatetimeTZDtype) or np.issubdtype(df[col].dtype, np.datetime64):
                col_type = "Datetime"
            else:
                col_type = "Categorical"

            columns_info.append({
                "column": col,
                "type": dtype,
                "general_type": col_type,
                "missing": missing,
                "missing_pct": missing_pct,
                "unique_values": unique_count
            })

        duplicates = int(df.duplicated().sum())

        return {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "duplicates": duplicates,
            "columns": columns_info
        }

    def clean_missing(self, df: pd.DataFrame, method: str = "mean", columns: list = None) -> pd.DataFrame:
        """
        Fills or drops missing values based on the specified method.
        Methods:
          - 'mean': Fills numerical missing values with the mean, categorical with mode.
          - 'median': Fills numerical missing values with the median, categorical with mode.
          - 'mode': Fills all missing values with mode.
          - 'drop': Drops rows with missing values.
        """
        df_clean = df.copy()
        cols_to_clean = columns if columns else df_clean.columns

        for col in cols_to_clean:
            if col not in df_clean.columns:
                continue
            
            if df_clean[col].isnull().sum() == 0:
                continue

            if method == "drop":
                df_clean = df_clean.dropna(subset=[col])
            else:
                if np.issubdtype(df_clean[col].dtype, np.number):
                    if method == "mean":
                        fill_value = df_clean[col].mean()
                    elif method == "median":
                        fill_value = df_clean[col].median()
                    else:  # mode
                        fill_value = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 0
                else:
                    # Categorical / Object gets filled with mode
                    fill_value = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else "Unknown"

                # Replace values (handling pandas warning)
                df_clean[col] = df_clean[col].fillna(fill_value)

        return df_clean

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Removes duplicate rows.
        """
        return df.drop_duplicates()

    def preview(self, df: pd.DataFrame, max_rows: int = 15) -> dict:
        """
        Returns a clean JSON-friendly preview of the dataset.
        """
        preview_df = df.head(max_rows).copy()
        
        # Convert any timestamp columns or infinite numbers to JSON serializable formats
        for col in preview_df.columns:
            if isinstance(preview_df[col].dtype, pd.DatetimeTZDtype) or np.issubdtype(preview_df[col].dtype, np.datetime64):
                preview_df[col] = preview_df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                # Fill inf or -inf to allow JSON conversion
                preview_df[col] = preview_df[col].replace([np.inf, -np.inf], np.nan)
                
        # Fill remaining NaNs with None so it translates to JSON null
        preview_df = preview_df.astype(object).where(pd.notnull(preview_df), None)

        return {
            "columns": list(df.columns),
            "data": preview_df.to_dict(orient="records")
        }
