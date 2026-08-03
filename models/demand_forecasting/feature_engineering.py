"""
==============================================================
feature_engineering.py
==============================================================

Reproduces the exact feature engineering pipeline used during 
XGBoost model training and supports iterative multi-week forecasting.

Author : Abhijeet
Project: Retail Intelligence Platform
"""

import os
import numpy as np
import pandas as pd


class FeatureEngineering:

    def __init__(self):
        self.df = None
        self.feature_df = None

    # ==========================================================
    # Load Dataset
    # ==========================================================

    def load_data(self, parquet_path=None, csv_path=None):
        """Loads dataset from Parquet or CSV sources."""
        print("=" * 70)
        print("LOADING DATASET")
        print("=" * 70)

        if parquet_path is not None and os.path.exists(parquet_path):
            print(f"Loading Parquet dataset from: {parquet_path}")
            self.df = pd.read_parquet(parquet_path)
            print("✔ Parquet Loaded")
            return self.df

        if csv_path is not None and os.path.exists(csv_path):
            print(f"Loading CSV dataset from: {csv_path}")
            self.df = pd.read_csv(csv_path)
            print("✔ CSV Loaded")
            return self.df

        raise FileNotFoundError(
            "No input dataset found. Provide valid parquet_path or csv_path."
        )

    def dataset_info(self):
        """Prints basic dataset info."""
        print(self.df.head())
        print("\nShape:", self.df.shape)
        return self.df

    # ==========================================================
    # Data Cleaning & Validation
    # ==========================================================

    def clean_data(self):
        """Performs data cleaning matching model training steps."""
        print("=" * 70)
        print("DATA CLEANING")
        print("=" * 70)

        df = self.df.copy()

        rename_dict = {
            "sale_date": "purchase_date",
            "category_english": "product_category",
            "num_orders": "total_items_sold",
            "total_freight": "total_freight_revenue",
        }

        for old_col, new_col in rename_dict.items():
            if old_col in df.columns:
                df.rename(columns={old_col: new_col}, inplace=True)

        df["purchase_date"] = pd.to_datetime(
            df["purchase_date"], errors="coerce"
        )
        df = df.drop_duplicates().dropna(subset=["purchase_date"])

        numeric_cols = [
            "total_items_sold",
            "total_revenue",
            "total_freight_revenue",
        ]
        for c in numeric_cols:
            if c in df.columns:
                df[c] = df[c].fillna(0)

        df = df[(df["total_items_sold"] >= 0) & (df["total_revenue"] >= 0)]
        df = df.sort_values(["purchase_date", "product_category"]).reset_index(
            drop=True
        )

        self.df = df
        return self.df

    # ==========================================================
    # Weekly Feature Engineering
    # ==========================================================

    def create_weekly_features(self):
        """Creates the weekly aggregated features used during model training."""
        print("=" * 70)
        print("WEEKLY FEATURE ENGINEERING")
        print("=" * 70)

        df = self.df.copy()

        df["week_start"] = df["purchase_date"] - pd.to_timedelta(
            df["purchase_date"].dt.weekday, unit="D"
        )

        weekly = df.groupby(
            ["week_start", "product_category"], as_index=False
        ).agg(
            {
                "total_items_sold": "sum",
                "total_revenue": "sum",
                "total_freight_revenue": "sum",
            }
        )

        weekly["unit_price"] = np.where(
            weekly["total_items_sold"] > 0,
            weekly["total_revenue"] / weekly["total_items_sold"],
            0,
        )

        weekly = weekly.sort_values(["product_category", "week_start"])

        weekly["year"] = weekly["week_start"].dt.year
        weekly["week_of_year"] = (
            weekly["week_start"].dt.isocalendar().week.astype(int)
        )
        weekly["month"] = weekly["week_start"].dt.month
        weekly["quarter"] = weekly["week_start"].dt.quarter

        feature_df = []

        for category, group in weekly.groupby("product_category"):
            group = group.copy()

            group["lag_qty_1"] = group["total_items_sold"].shift(1)
            group["lag_qty_2"] = group["total_items_sold"].shift(2)
            group["lag_qty_3"] = group["total_items_sold"].shift(3)
            group["lag_qty_4"] = group["total_items_sold"].shift(4)
            group["lag_qty_8"] = group["total_items_sold"].shift(8)
            group["lag_qty_12"] = group["total_items_sold"].shift(12)

            group["lag_price_1"] = group["unit_price"].shift(1)
            group["lag_price_2"] = group["unit_price"].shift(2)

            group["rolling_mean_4"] = (
                group["total_items_sold"].rolling(4).mean()
            )
            group["rolling_mean_12"] = (
                group["total_items_sold"].rolling(12).mean()
            )

            group["rolling_std_4"] = (
                group["total_items_sold"].rolling(4).std()
            )
            group["rolling_std_12"] = (
                group["total_items_sold"].rolling(12).std()
            )

            group["qty_growth"] = group["total_items_sold"] - group["lag_qty_1"]
            group["price_change"] = group["unit_price"] - group["lag_price_1"]
            group["log_qty"] = np.log1p(group["total_items_sold"])

            feature_df.append(group)

        weekly = pd.concat(feature_df, ignore_index=True)
        weekly = weekly.dropna().reset_index(drop=True)

        self.feature_df = weekly
        return weekly

    # ==========================================================
    # Prepare Prediction Data (1 Week Single Step)
    # ==========================================================

    def prepare_prediction_data(self):
        """Creates the final feature matrix for a 1-week XGBoost prediction."""
        df = self.feature_df.copy()

        latest_df = (
            df.sort_values("week_start")
            .groupby("product_category")
            .tail(1)
            .reset_index(drop=True)
        )

        FEATURE_COLS = [
            "year",
            "week_of_year",
            "month",
            "quarter",
            "lag_qty_1",
            "lag_qty_2",
            "lag_qty_3",
            "lag_qty_4",
            "lag_qty_8",
            "lag_qty_12",
            "rolling_mean_4",
            "rolling_mean_12",
            "rolling_std_4",
            "rolling_std_12",
            "unit_price",
            "lag_price_1",
            "lag_price_2",
            "price_change",
            "qty_growth",
        ]

        missing = [c for c in FEATURE_COLS if c not in latest_df.columns]
        if len(missing) > 0:
            raise Exception(f"Missing Features:\n{missing}")

        X = latest_df[FEATURE_COLS].copy()
        return X, latest_df

    # ==========================================================
    # Predict Single Week
    # ==========================================================

    def predict(self, model):
        """Predicts single week demand using trained XGBoost model."""
        X, latest_df = self.prepare_prediction_data()
        pred_log = model.predict(X)
        pred_qty = np.expm1(pred_log)

        latest_df["Predicted_Quantity"] = pred_qty.round().astype(int)

        return latest_df[
            ["week_start", "product_category", "Predicted_Quantity"]
        ]

    # ==========================================================
    # 12-Week Multi-Step Recursive Forecast Generator
    # ==========================================================

    def predict_next_12_weeks(self, model):
        """Generates an iterative 12-week forecast using exact model features."""
        df_history = self.feature_df.copy()

        # Exact 19 Trained Features Required by Model
        FEATURE_COLS = [
            "year",
            "week_of_year",
            "month",
            "quarter",
            "lag_qty_1",
            "lag_qty_2",
            "lag_qty_3",
            "lag_qty_4",
            "lag_qty_8",
            "lag_qty_12",
            "rolling_mean_4",
            "rolling_mean_12",
            "rolling_std_4",
            "rolling_std_12",
            "unit_price",
            "lag_price_1",
            "lag_price_2",
            "price_change",
            "qty_growth",
        ]

        all_forecasts = []

        for category, cat_df in df_history.groupby("product_category"):
            cat_df = cat_df.sort_values("week_start").reset_index(drop=True)

            history = cat_df["total_items_sold"].tolist()
            prices = cat_df["unit_price"].tolist()
            last_date = cat_df["week_start"].max()

            avg_price = (
                np.mean(prices[-4:]) if len(prices) >= 4 else prices[-1]
            )

            for step in range(1, 13):
                next_date = last_date + pd.Timedelta(weeks=step)

                # Recompute Lags dynamically from history
                l1 = history[-1]
                l2 = history[-2] if len(history) >= 2 else l1
                l3 = history[-3] if len(history) >= 3 else l2
                l4 = history[-4] if len(history) >= 4 else l3
                l8 = history[-8] if len(history) >= 8 else l4
                l12 = history[-12] if len(history) >= 12 else l8

                rm4 = np.mean(history[-4:])
                rm12 = np.mean(history[-12:])
                rs4 = np.std(history[-4:], ddof=1) if len(history) >= 4 else 0
                rs12 = (
                    np.std(history[-12:], ddof=1) if len(history) >= 12 else 0
                )

                year = next_date.year
                week_of_year = int(next_date.isocalendar().week)
                month = next_date.month
                quarter = next_date.quarter

                lag_p1 = prices[-1]
                lag_p2 = prices[-2] if len(prices) >= 2 else lag_p1
                p_change = avg_price - lag_p1
                q_growth = l1 - l2

                row_dict = {
                    "year": year,
                    "week_of_year": week_of_year,
                    "month": month,
                    "quarter": quarter,
                    "lag_qty_1": l1,
                    "lag_qty_2": l2,
                    "lag_qty_3": l3,
                    "lag_qty_4": l4,
                    "lag_qty_8": l8,
                    "lag_qty_12": l12,
                    "rolling_mean_4": rm4,
                    "rolling_mean_12": rm12,
                    "rolling_std_4": rs4,
                    "rolling_std_12": rs12,
                    "unit_price": avg_price,
                    "lag_price_1": lag_p1,
                    "lag_price_2": lag_p2,
                    "price_change": p_change,
                    "qty_growth": q_growth,
                }

                X_input = pd.DataFrame([row_dict])[FEATURE_COLS]

                # Model Prediction
                pred_log = model.predict(X_input)[0]
                pred_qty = int(np.round(np.expm1(pred_log)))
                pred_qty = max(0, pred_qty)

                history.append(pred_qty)
                prices.append(avg_price)

                all_forecasts.append(
                    {
                        "week_start": next_date,
                        "forecast_week_num": step,
                        "product_category": category,
                        "Predicted_Quantity": pred_qty,
                    }
                )

        return pd.DataFrame(all_forecasts)