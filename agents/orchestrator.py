import re
import pandas as pd
import numpy as np
from agents.processing import DataProcessingAgent
from agents.analysis import AnalysisAgent
from agents.visualization import VisualizationAgent
from agents.prediction import PredictionAgent

class OrchestratorAgent:
    """
    Main entry point for agent logic. Interprets user prompts, decides which sub-agents
    should be called, handles flow control, and formats beautiful response structures.
    """
    def __init__(self):
        self.name = "DataMind Orchestrator"
        self.processing_agent = DataProcessingAgent()
        self.analysis_agent = AnalysisAgent()
        self.visualization_agent = VisualizationAgent()
        self.prediction_agent = PredictionAgent()

    def process_query(self, session_id: str, df: pd.DataFrame, query: str) -> dict:
        """
        Main routing engine. Inspects the query, runs matching heuristics,
        calls sub-agents, gathers thoughts, and outputs a standardized response.
        """
        thoughts = []
        thoughts.append(f"[{self.name}] Received user query: '{query}'")
        thoughts.append(f"[{self.name}] Inspecting active dataset schema (columns={list(df.columns)})")

        query_lower = query.lower().strip()

        # Step 1: Clean/Duplicate handling
        if any(w in query_lower for w in ["clean", "fill", "missing", "nan", "null", "duplicate", "dedup"]):
            thoughts.append(f"[{self.name}] Query matches data cleaning intent. Invoking Data Processing Agent...")
            return self._handle_data_cleaning(df, query_lower, thoughts)

        # Step 2: Visualization / Charting handling
        if any(w in query_lower for w in ["chart", "plot", "graph", "histogram", "scatter", "bar", "line", "box", "visualize", "heatmap"]):
            thoughts.append(f"[{self.name}] Query matches plotting intent. Invoking Visualization Agent...")
            return self._handle_visualization(df, query_lower, thoughts)

        # Step 3: ML Modeling / Prediction handling
        if any(w in query_lower for w in ["predict", "train", "model", "forecast", "regression", "classify", "classification", "random forest"]):
            thoughts.append(f"[{self.name}] Query matches Machine Learning intent. Invoking Prediction Agent...")
            return self._handle_ml_request(df, query_lower, thoughts)

        # Step 4: Outliers & Anomalies handling
        if any(w in query_lower for w in ["outlier", "anomaly", "anomalies", "deviation", "extreme"]):
            thoughts.append(f"[{self.name}] Query matches anomaly detection intent. Invoking Analysis Agent...")
            return self._handle_outlier_detection(df, query_lower, thoughts)

        # Step 5: Correlation handling
        if any(w in query_lower for w in ["correlate", "correlation", "relation", "relationship"]):
            thoughts.append(f"[{self.name}] Query matches correlation analysis intent. Invoking Analysis Agent...")
            return self._handle_correlation(df, query_lower, thoughts)

        # Step 6: Summary / Describe handling
        if any(w in query_lower for w in ["describe", "summary", "summarize", "stats", "statistics"]):
            thoughts.append(f"[{self.name}] Query matches descriptive profiling intent. Invoking Analysis Agent...")
            return self._handle_summary(df, thoughts)

        # Step 7: Fallback to General Table Query / Query Search
        thoughts.append(f"[{self.name}] Query matches general data inspection intent. Running analytical heuristics...")
        return self._handle_general_query(df, query_lower, thoughts)

    def _handle_data_cleaning(self, df: pd.DataFrame, query: str, thoughts: list) -> dict:
        thoughts.append(f"[{self.processing_agent.name}] Inspecting columns for missing values or duplicates...")
        summary = self.processing_agent.get_summary(df)
        
        has_missing = any(c["missing"] > 0 for c in summary["columns"])
        has_dups = summary["duplicates"] > 0

        markdown = "### Data Processing & Cleaning Analysis\n\n"
        actions_taken = []
        new_df = df.copy()

        if has_dups:
            thoughts.append(f"[{self.processing_agent.name}] Removing {summary['duplicates']} duplicate rows.")
            new_df = self.processing_agent.remove_duplicates(new_df)
            actions_taken.append(f"Removed **{summary['duplicates']}** duplicate records.")
        
        if has_missing:
            # Check if user specified a method
            method = "mean"
            if "median" in query:
                method = "median"
            elif "mode" in query or "frequent" in query:
                method = "mode"
            elif "drop" in query or "remove" in query:
                method = "drop"

            thoughts.append(f"[{self.processing_agent.name}] Imputing missing values using the **'{method}'** method.")
            new_df = self.processing_agent.clean_missing(new_df, method=method)
            actions_taken.append(f"Imputed missing fields using the **{method.upper()}** algorithm.")

        if not actions_taken:
            thoughts.append(f"[{self.processing_agent.name}] No immediate cleaning actions required. Dataset is already clean.")
            markdown += "Your dataset is already in a pristine state! No missing values or duplicate rows were detected.\n"
            return {"thoughts": thoughts, "markdown": markdown}

        markdown += "I have successfully processed and cleaned the dataset. Here is what was accomplished:\n\n"
        for act in actions_taken:
            markdown += f"- {act}\n"
        
        markdown += f"\n**New dataset shape:** `{new_df.shape[0]} rows` × `{new_df.shape[1]} columns`.\n"
        markdown += "\n*Note: The cleaned dataset has been updated in-memory for your active session.*"
        
        return {
            "thoughts": thoughts,
            "markdown": markdown,
            "cleaned_df": new_df # Handled by server state saver
        }

    def _handle_visualization(self, df: pd.DataFrame, query: str, thoughts: list) -> dict:
        # Detect column names mentioned in the query
        columns = list(df.columns)
        found_cols = []
        for col in columns:
            # Match word-bounded column names
            if re.search(r'\b' + re.escape(col.lower()) + r'\b', query):
                found_cols.append(col)

        # Try to identify chart type
        chart_type = "bar"
        for t in ["scatter", "line", "histogram", "box", "heatmap"]:
            if t in query:
                chart_type = t
                break

        thoughts.append(f"[{self.visualization_agent.name}] Detected chart type intent: '{chart_type}'")
        
        if chart_type == "heatmap":
            thoughts.append(f"[{self.visualization_agent.name}] Running Heatmap config generator on numerical columns...")
            chart_config = self.visualization_agent.generate_chart(df, "heatmap", "")
            if "error" in chart_config:
                thoughts.append(f"[{self.visualization_agent.name}] ERROR: {chart_config['error']}")
                return {"thoughts": thoughts, "markdown": f"**Failed to build Heatmap:** {chart_config['error']}"}
            
            return {
                "thoughts": thoughts,
                "markdown": "### Dynamic Correlation Heatmap Generated\nI have evaluated the numeric parameters and produced an interactive correlation heatmap in the visual panel.",
                "chart": chart_config
            }

        if len(found_cols) == 0:
            # Fallback: Find first numeric columns
            numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
            cat_cols = list(df.select_dtypes(exclude=[np.number]).columns)
            if len(numeric_cols) >= 2:
                found_cols = [numeric_cols[0], numeric_cols[1]]
                chart_type = "scatter"
            elif len(numeric_cols) == 1:
                found_cols = [numeric_cols[0]]
                chart_type = "histogram"
            elif len(cat_cols) >= 1:
                found_cols = [cat_cols[0]]
                chart_type = "bar"
            else:
                found_cols = [columns[0]]
                chart_type = "bar"
            
            thoughts.append(f"[{self.visualization_agent.name}] No explicit columns detected in query. Auto-selected default columns: {found_cols}")
        elif len(found_cols) == 1:
            thoughts.append(f"[{self.visualization_agent.name}] One column detected: '{found_cols[0]}'")
            if chart_type == "bar" or chart_type == "box" or chart_type == "histogram":
                pass
            else:
                chart_type = "histogram"
        else:
            thoughts.append(f"[{self.visualization_agent.name}] Multiple columns detected: {found_cols[:2]}")

        x = found_cols[0]
        y = found_cols[1] if len(found_cols) > 1 else None
        
        thoughts.append(f"[{self.visualization_agent.name}] Formatting Plotly traces for X='{x}', Y='{y}' using style='{chart_type}'...")
        chart_config = self.visualization_agent.generate_chart(df, chart_type, x, y)
        
        if "error" in chart_config:
            thoughts.append(f"[{self.visualization_agent.name}] ERROR: {chart_config['error']}")
            return {"thoughts": thoughts, "markdown": f"**Visualization generation failed:** {chart_config['error']}"}

        y_str = f" against **{y}**" if y else ""
        return {
            "thoughts": thoughts,
            "markdown": f"### Visualization Generated successfully!\nI have created an interactive **{chart_type.upper()}** chart displaying **{x}**{y_str}.\n\n*Review the visual panel on the right to interact with the chart.*",
            "chart": chart_config
        }

    def _handle_ml_request(self, df: pd.DataFrame, query: str, thoughts: list) -> dict:
        # Ask user or prepare defaults
        columns = list(df.columns)
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        
        # Try to identify target
        target = None
        for col in columns:
            if f"predict {col.lower()}" in query or f"target {col.lower()}" in query or f"predicting {col.lower()}" in query:
                target = col
                break
        
        if not target:
            # Scan columns mentioned near "predict"
            matches = re.findall(r'(?:predict|target|for)\s+([a-zA-Z0-9_\-\s]+)', query)
            for m in matches:
                m_strip = m.strip()
                for c in columns:
                    if c.lower() == m_strip.lower():
                        target = c
                        break
        
        # Default target to last column if none found
        if not target:
            target = columns[-1]
            thoughts.append(f"[{self.prediction_agent.name}] Target column not explicitly detected. Defaulting to last column: '{target}'")
        else:
            thoughts.append(f"[{self.prediction_agent.name}] Detected Target column: '{target}'")

        # Select features: all numeric/categorical columns except target
        features = [col for col in columns if col != target]
        
        # Try to identify model type
        model_type = "random_forest"
        if "linear" in query or "regression" in query:
            model_type = "linear"
        elif "tree" in query:
            model_type = "decision_tree"
        elif "forest" in query or "rf" in query:
            model_type = "random_forest"

        thoughts.append(f"[{self.prediction_agent.name}] Selected Feature Columns: {features[:5]}... (Total: {len(features)})")
        thoughts.append(f"[{self.prediction_agent.name}] Target Type: {df[target].dtype}. Modeling algorithm: '{model_type}'")

        # Return a instruction code that triggers dynamic ML training on the server side
        return {
            "thoughts": thoughts,
            "markdown": f"### Machine Learning Model Configuration Setup\n\nI have parsed your ML request!\n- **Target Column**: `{target}`\n- **Algorithm**: `{model_type.upper()}`\n- **Features Selected**: {', '.join([f'`{f}`' for f in features[:5]])} (Total: {len(features)})\n\nClick the **Train Model** button in the ML Panel to execute this training live!",
            "ml_train": {
                "target": target,
                "features": features,
                "model_type": model_type
            }
        }

    def _handle_outlier_detection(self, df: pd.DataFrame, query: str, thoughts: list) -> dict:
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        if not numeric_cols:
            return {"thoughts": thoughts, "markdown": "No numerical columns found in the dataset to perform outlier detection."}
            
        # Check if a specific column is requested
        selected_cols = []
        for col in numeric_cols:
            if col.lower() in query:
                selected_cols.append(col)
                
        if not selected_cols:
            selected_cols = numeric_cols[:3] # Default to top 3
            thoughts.append(f"[{self.analysis_agent.name}] Auto-selecting numerical columns for IQR outlier check: {selected_cols}")
        else:
            thoughts.append(f"[{self.analysis_agent.name}] Checking outliers in user-selected columns: {selected_cols}")

        report = self.analysis_agent.detect_outliers(df, selected_cols)
        
        markdown = "### IQR Outlier Detection Report\n\n"
        markdown += "I analyzed the numeric ranges using the **Interquartile Range (IQR)** method (threshold: 1.5 IQR outside bounds):\n\n"
        
        for col, r in report.items():
            markdown += f"#### Column: `{col}`\n"
            markdown += f"- **Outlier Rows Found:** {r['outliers_count']} rows (*{r['percentage']}%* of dataset)\n"
            markdown += f"- **Healthy Bounds:** `[{round(r['lower_bound'], 3)} to {round(r['upper_bound'], 3)}]`\n"
            markdown += f"- **Quartiles:** Q1 (25%) = `{round(r['q1'], 3)}`, Q3 (75%) = `{round(r['q3'], 3)}`\n\n"

        return {"thoughts": thoughts, "markdown": markdown}

    def _handle_correlation(self, df: pd.DataFrame, query: str, thoughts: list) -> dict:
        thoughts.append(f"[{self.analysis_agent.name}] Performing Pearson correlation analysis on numerical columns...")
        corr_data = self.analysis_agent.get_correlations(df)
        
        if not corr_data["top_correlations"]:
            thoughts.append(f"[{self.analysis_agent.name}] Insufficient numerical columns for correlations.")
            return {"thoughts": thoughts, "markdown": "### Correlation Analysis\nNot enough numerical columns are present in the dataset to compute correlation profiles."}

        markdown = "### Strongest Linear Correlations Detected\n\n"
        markdown += "Here are the top linear relationships calculated using Pearson correlation coefficients (range -1 to +1):\n\n"
        
        for idx, c in enumerate(corr_data["top_correlations"][:8]):
            strength = "Strong" if c["abs_coef"] > 0.7 else ("Moderate" if c["abs_coef"] > 0.4 else "Weak")
            direction = "positive" if c["coefficient"] > 0 else "negative"
            markdown += f"{idx+1}. **`{c['col1']}`** & **`{c['col2']}`**\n"
            markdown += f"   - Correlation Coefficient: **`{c['coefficient']}`**\n"
            markdown += f"   - Strength: **{strength} {direction} relationship**\n\n"

        # Generate a heatmap automatically to accompany correlation answers
        heatmap_config = self.visualization_agent.generate_chart(df, "heatmap", "")
        
        return {
            "thoughts": thoughts,
            "markdown": markdown,
            "chart": heatmap_config if "error" not in heatmap_config else None
        }

    def _handle_summary(self, df: pd.DataFrame, thoughts: list) -> dict:
        thoughts.append(f"[{self.analysis_agent.name}] Generating numerical statistical profiles and categorical distribution counts...")
        stats = self.analysis_agent.get_descriptive_stats(df)
        
        markdown = "### Dataset Descriptive Summary\n\n"
        
        if stats.get("numeric"):
            markdown += "#### Numerical Column Statistics\n\n"
            markdown += "| Column | Mean | Std Dev | Min | Median (50%) | Max |\n"
            markdown += "|---|---|---|---|---|---|\n"
            for col, item in stats["numeric"].items():
                mean_str = f"{round(item['mean'], 3)}" if item['mean'] is not None else "N/A"
                std_str = f"{round(item['std'], 3)}" if item['std'] is not None else "N/A"
                min_str = f"{round(item['min'], 3)}" if item['min'] is not None else "N/A"
                med_str = f"{round(item['50%'], 3)}" if item['50%'] is not None else "N/A"
                max_str = f"{round(item['max'], 3)}" if item['max'] is not None else "N/A"
                markdown += f"| `{col}` | {mean_str} | {std_str} | {min_str} | {med_str} | {max_str} |\n"
            markdown += "\n"

        if stats.get("categorical"):
            markdown += "#### Categorical Column Distributions\n\n"
            for col, item in stats["categorical"].items():
                markdown += f"- **`{col}`** ({item['unique_count']} unique categories):\n"
                tops = [f"`{val}` ({count})" for val, count in item["top_values"].items()]
                markdown += "  - Top values: " + ", ".join(tops[:4]) + "\n"

        return {"thoughts": thoughts, "markdown": markdown}

    def _handle_general_query(self, df: pd.DataFrame, query: str, thoughts: list) -> dict:
        """
        Fallback search/regex engine to query specific rows/stats.
        E.g. "What is average age?" or "Max value of sales?"
        """
        columns = list(df.columns)
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

        # Match "average of X" or "mean of X"
        match_mean = re.search(r'(?:average|mean)\s+(?:of\s+)?([a-zA-Z0-9_\-\s]+)', query)
        if match_mean:
            col_name = match_mean.group(1).strip()
            for c in numeric_cols:
                if c.lower() == col_name.lower():
                    val = df[c].mean()
                    thoughts.append(f"[{self.analysis_agent.name}] Evaluated average for column '{c}': {val}")
                    return {
                        "thoughts": thoughts,
                        "markdown": f"### Stat Calculation\n\nThe average/mean value for the column **`{c}`** is **`{round(float(val), 4)}`**."
                    }

        # Match "max of X" or "maximum of X"
        match_max = re.search(r'(?:max|maximum|highest)\s+(?:of\s+)?([a-zA-Z0-9_\-\s]+)', query)
        if match_max:
            col_name = match_max.group(1).strip()
            for c in numeric_cols:
                if c.lower() == col_name.lower():
                    val = df[c].max()
                    thoughts.append(f"[{self.analysis_agent.name}] Evaluated maximum for column '{c}': {val}")
                    return {
                        "thoughts": thoughts,
                        "markdown": f"### Stat Calculation\n\nThe maximum/highest value in the column **`{c}`** is **`{float(val)}`**."
                    }

        # Match "min of X" or "minimum of X"
        match_min = re.search(r'(?:min|minimum|lowest)\s+(?:of\s+)?([a-zA-Z0-9_\-\s]+)', query)
        if match_min:
            col_name = match_min.group(1).strip()
            for c in numeric_cols:
                if c.lower() == col_name.lower():
                    val = df[c].min()
                    thoughts.append(f"[{self.analysis_agent.name}] Evaluated minimum for column '{c}': {val}")
                    return {
                        "thoughts": thoughts,
                        "markdown": f"### Stat Calculation\n\nThe minimum/lowest value in the column **`{c}`** is **`{float(val)}`**."
                    }

        # If it's a general question, output schema overview
        thoughts.append(f"[{self.name}] Could not locate a specific mathematical pattern. Displaying active dataset overview.")
        row_count = df.shape[0]
        col_count = df.shape[1]
        
        markdown = f"### Active Dataset Profile\n\n"
        markdown += f"I am connected to an active dataset containing **{row_count} rows** and **{col_count} columns**.\n\n"
        markdown += "**Available Columns for Queries / Cleaning / Charts:**\n"
        for col in columns:
            col_type = "Numerical" if col in numeric_cols else "Categorical"
            markdown += f"- `{col}` ({col_type} column)\n"
            
        markdown += "\n\nTry asking queries like:\n"
        markdown += "- *\"Show summary of correlations\"*\n"
        markdown += "- *\"Find outliers in the numerical columns\"*\n"
        markdown += "- *\"Plot a bar chart of [column X] against [column Y]\"*\n"
        markdown += "- *\"Predict [column X] using [column Y] and [column Z]\"*"
        
        return {"thoughts": thoughts, "markdown": markdown}
