import pandas as pd
import numpy as np

class VisualizationAgent:
    """
    Responsible for generating high-quality chart schemas (Plotly.js compatible) 
    based on variables and requested styles.
    """
    def __init__(self):
        self.name = "Visualization Agent"

    def generate_chart(self, df: pd.DataFrame, chart_type: str, x_col: str, y_col: str = None, color_col: str = None) -> dict:
        """
        Generates Plotly.js compatible traces and layouts for rich interactive frontend charting.
        """
        chart_type = chart_type.lower()

        # Data validation
        if chart_type != "heatmap":
            if x_col not in df.columns:
                return {"error": f"Column '{x_col}' not found in dataset."}
            
            if y_col and y_col not in df.columns:
                return {"error": f"Column '{y_col}' not found in dataset."}
        
        try:
            if chart_type == "heatmap":
                return self._generate_correlation_heatmap(df)
            elif chart_type == "bar":
                return self._generate_bar_chart(df, x_col, y_col, color_col)
            elif chart_type == "scatter":
                return self._generate_scatter_plot(df, x_col, y_col, color_col)
            elif chart_type == "line":
                return self._generate_line_chart(df, x_col, y_col, color_col)
            elif chart_type == "histogram":
                return self._generate_histogram(df, x_col)
            elif chart_type == "box":
                return self._generate_box_plot(df, x_col, y_col)
            else:
                return {"error": f"Unsupported chart type: {chart_type}"}
        except Exception as e:
            return {"error": f"Failed to generate chart config: {str(e)}"}

    def _generate_correlation_heatmap(self, df: pd.DataFrame) -> dict:
        """
        Generates a 2D Correlation Heatmap definition.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.empty or len(numeric_df.columns) < 2:
            return {"error": "Insufficient numerical columns for correlation heatmap."}
        
        corr = numeric_df.corr().round(2)
        columns = list(corr.columns)
        
        # Build 2D grid for z-values
        z_data = []
        for col in columns:
            row_vals = []
            for row_col in columns:
                val = corr[col][row_col]
                row_vals.append(float(val) if not np.isnan(val) else 0.0)
            z_data.append(row_vals)

        trace = {
            "x": columns,
            "y": columns,
            "z": z_data,
            "type": "heatmap",
            "colorscale": "Viridis",
            "reversescale": True,
            "showscale": True
        }

        layout = {
            "title": "Correlation Matrix Heatmap",
            "xaxis": {"automargin": True},
            "yaxis": {"automargin": True},
            "margin": {"t": 50, "b": 50, "l": 50, "r": 50}
        }

        return {
            "data": [trace],
            "layout": layout
        }

    def _generate_bar_chart(self, df: pd.DataFrame, x_col: str, y_col: str = None, color_col: str = None) -> dict:
        """
        Generates a bar chart. If y_col is missing, counts frequency of x_col.
        """
        # Case 1: Count chart (Single categorical variable)
        if not y_col:
            val_counts = df[x_col].value_counts().head(20) # Top 20 for readability
            x_data = [str(i) for i in val_counts.index]
            y_data = [int(v) for v in val_counts.values]
            
            trace = {
                "x": x_data,
                "y": y_data,
                "type": "bar",
                "marker": {"color": "#a855f7"} # Violet theme
            }
            
            layout = {
                "title": f"Frequency Count of {x_col}",
                "xaxis": {"title": x_col, "type": "category", "automargin": True},
                "yaxis": {"title": "Count", "automargin": True}
            }
            
            return {"data": [trace], "layout": layout}
            
        # Case 2: X and Y numerical / categorical variables
        # We aggregate if size is too large (> 50 rows) to keep chart responsive & beautiful
        if len(df) > 50:
            agg_df = df.groupby(x_col)[y_col].mean().reset_index().head(25)
            x_data = [str(i) for i in agg_df[x_col]]
            y_data = [float(v) if not np.isnan(v) else 0.0 for v in agg_df[y_col]]
            title = f"Average {y_col} by {x_col} (Top 25)"
        else:
            x_data = [str(i) for i in df[x_col]]
            y_data = [float(v) if not np.isnan(v) else 0.0 for v in df[y_col]]
            title = f"{y_col} vs {x_col}"

        trace = {
            "x": x_data,
            "y": y_data,
            "type": "bar",
            "marker": {"color": "#6366f1"} # Indigo theme
        }

        layout = {
            "title": title,
            "xaxis": {"title": x_col, "type": "category", "automargin": True},
            "yaxis": {"title": y_col, "automargin": True}
        }

        return {"data": [trace], "layout": layout}

    def _generate_scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None) -> dict:
        """
        Generates a 2D Scatter Plot.
        """
        if not y_col:
            return {"error": "Scatter plot requires both x and y variables."}
            
        traces = []
        
        # Handle colored categorization
        if color_col and color_col in df.columns:
            # Maximum 5 categories for coloring to avoid overcrowding
            categories = df[color_col].dropna().unique()[:6]
            for cat in categories:
                sub_df = df[df[color_col] == cat].head(500) # Limit points
                traces.append({
                    "x": [float(v) if np.issubdtype(type(v), np.number) else str(v) for v in sub_df[x_col]],
                    "y": [float(v) if not np.isnan(v) else 0.0 for v in sub_df[y_col]],
                    "mode": "markers",
                    "type": "scatter",
                    "name": str(cat),
                    "marker": {"size": 8, "opacity": 0.8}
                })
        else:
            sub_df = df.head(1000) # Sample to avoid overloading
            traces.append({
                "x": [float(v) if np.issubdtype(type(v), np.number) else str(v) for v in sub_df[x_col]],
                "y": [float(v) if not np.isnan(v) else 0.0 for v in sub_df[y_col]],
                "mode": "markers",
                "type": "scatter",
                "marker": {"size": 8, "color": "#06b6d4", "opacity": 0.75} # Cyan theme
            })

        layout = {
            "title": f"Scatter Plot of {y_col} vs {x_col}",
            "xaxis": {"title": x_col, "automargin": True},
            "yaxis": {"title": y_col, "automargin": True},
            "hovermode": "closest"
        }

        return {"data": traces, "layout": layout}

    def _generate_line_chart(self, df: pd.DataFrame, x_col: str, y_col: str, color_col: str = None) -> dict:
        """
        Generates a line plot.
        """
        if not y_col:
            return {"error": "Line chart requires both x and y columns."}
            
        # Sample or aggregate if needed, sort by X for continuous line
        sorted_df = df.sort_values(by=x_col).head(500) # Limit lines
        
        trace = {
            "x": [str(v) for v in sorted_df[x_col]],
            "y": [float(v) if not np.isnan(v) else 0.0 for v in sorted_df[y_col]],
            "type": "scatter",
            "mode": "lines+markers",
            "line": {"color": "#14b8a6", "width": 2.5}, # Teal
            "marker": {"size": 5}
        }

        layout = {
            "title": f"Line Chart of {y_col} over {x_col}",
            "xaxis": {"title": x_col, "automargin": True},
            "yaxis": {"title": y_col, "automargin": True}
        }

        return {"data": [trace], "layout": layout}

    def _generate_histogram(self, df: pd.DataFrame, x_col: str) -> dict:
        """
        Generates a histogram to show probability distribution.
        """
        x_data = df[x_col].dropna().values.tolist()
        
        trace = {
            "x": x_data,
            "type": "histogram",
            "marker": {"color": "#f43f5e", "line": {"color": "white", "width": 0.5}}, # Rose
            "opacity": 0.75
        }

        layout = {
            "title": f"Distribution Histogram of {x_col}",
            "xaxis": {"title": x_col, "automargin": True},
            "yaxis": {"title": "Frequency", "automargin": True}
        }

        return {"data": [trace], "layout": layout}

    def _generate_box_plot(self, df: pd.DataFrame, x_col: str, y_col: str = None) -> dict:
        """
        Generates a Box Plot.
        """
        traces = []
        if y_col:
            # If a second variable is present, group distributions by Y
            categories = df[y_col].dropna().unique()[:6]
            for cat in categories:
                sub_data = df[df[y_col] == cat][x_col].dropna().values.tolist()
                traces.append({
                    "y": sub_data,
                    "type": "box",
                    "name": str(cat)
                })
            title = f"Box Plot of {x_col} Grouped by {y_col}"
            y_axis_title = x_col
            x_axis_title = y_col
        else:
            x_data = df[x_col].dropna().values.tolist()
            traces.append({
                "y": x_data,
                "type": "box",
                "name": x_col,
                "marker": {"color": "#eab308"} # Yellow
            })
            title = f"Box Plot of {x_col}"
            y_axis_title = x_col
            x_axis_title = ""

        layout = {
            "title": title,
            "yaxis": {"title": y_axis_title, "automargin": True},
            "xaxis": {"title": x_axis_title, "automargin": True}
        }

        return {"data": traces, "layout": layout}
