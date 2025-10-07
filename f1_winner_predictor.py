import fastf1
import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import argparse
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, brier_score_loss
import logging
import warnings
from typing import Dict, Any, List, Optional
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
warnings.filterwarnings("ignore")

# Set up FastF1 cache
CACHE_DIR = Path("./cache")
fastf1.Cache.enable_cache(str(CACHE_DIR))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Simplified features for last 4 races
CORE_FEATURES = [
    "qualifying_position",
    "avg_practice_pace",
    "recent_form",
    "team_strength",
    "grid_penalty",
]


def calculate_softmax(scores: np.ndarray) -> np.ndarray:
    """Calculate softmax probabilities."""
    scores_exp = np.exp(scores - np.max(scores))
    return scores_exp / scores_exp.sum()


class LightweightF1Ingestor:
    """Lightweight data ingestor for last 4 races only."""

    def __init__(self):
        self.api_call_count = 0

    def get_session(self, year: int, gp: str, session_type: str) -> Optional[fastf1.core.Session]:
        """Get session data."""
        try:
            logging.info(f"Loading {year} {gp} {session_type}...")
            session = fastf1.get_session(year, gp, session_type)
            session.load(telemetry=False, weather=False, laps=(session_type != "Race"))
            self.api_call_count += 1
            return session
        except Exception as e:
            logging.warning(f"Could not load {session_type}: {e}")
            return None

    def load_last_n_races(self, year: int, n_races: int = 4) -> pd.DataFrame:
        """Load only the last N completed races."""
        try:
            schedule = fastf1.get_event_schedule(year)
            self.api_call_count += 1
        except Exception as e:
            logging.error(f"Could not fetch schedule: {e}")
            return pd.DataFrame()

        # Get completed races
        completed_races = []
        for _, event in schedule.iterrows():
            if event["EventName"] in ["Pre-Season Testing", "Testing"]:
                continue

            event_date = event["EventDate"]
            if hasattr(event_date, 'tz_localize'):
                event_date = event_date.tz_localize(None)

            if pd.Timestamp(event_date) < pd.Timestamp.now():
                completed_races.append((event_date, event))

        # Sort and take last n
        completed_races.sort(key=lambda x: x[0], reverse=True)
        completed_races = completed_races[:n_races]

        all_data = []
        for event_date, event in completed_races:
            race_name = event["EventName"]
            logging.info(f"Processing {race_name}...")

            race_data = self._process_race(year, race_name, event_date)
            if race_data is not None and not race_data.empty:
                all_data.append(race_data)

        if not all_data:
            return pd.DataFrame()

        df = pd.concat(all_data, ignore_index=True)
        logging.info(f"Loaded {len(all_data)} races with {len(df)} driver entries")
        return df

    def _process_race(self, year: int, race_name: str, race_date) -> Optional[pd.DataFrame]:
        """Process a single race weekend."""
        # Get race results
        race_session = self.get_session(year, race_name, "Race")
        if not race_session or not hasattr(race_session, 'results'):
            return None

        results = race_session.results
        df = pd.DataFrame({
            "Driver": results["Abbreviation"],
            "Team": results["TeamName"],
            "race_position": pd.to_numeric(results["Position"], errors='coerce'),
            "race_points": pd.to_numeric(results["Points"], errors='coerce').fillna(0),
        })

        df = df.dropna(subset=["race_position"])

        # Get qualifying
        quali_session = self.get_session(year, race_name, "Qualifying")
        if quali_session and hasattr(quali_session, 'results'):
            quali_results = quali_session.results
            quali_df = pd.DataFrame({
                "Driver": quali_results["Abbreviation"],
                "qualifying_position": pd.to_numeric(quali_results["Position"], errors='coerce')
            })
            df = df.merge(quali_df, on="Driver", how="left")
        else:
            df["qualifying_position"] = df["race_position"]

        # Get practice pace from FP2 (most representative)
        fp2_session = self.get_session(year, race_name, "FP2")
        if fp2_session and hasattr(fp2_session, 'laps') and not fp2_session.laps.empty:
            pace_data = []
            for driver in df["Driver"].unique():
                driver_laps = fp2_session.laps[fp2_session.laps["Driver"] == driver]
                if len(driver_laps) >= 3:
                    try:
                        lap_times = driver_laps["LapTime"].dt.total_seconds().dropna()
                        if len(lap_times) >= 3:
                            # Take median of middle 50%
                            q25, q75 = lap_times.quantile([0.25, 0.75])
                            clean_times = lap_times[(lap_times >= q25) & (lap_times <= q75)]
                            if len(clean_times) > 0:
                                pace_data.append({"Driver": driver, "avg_practice_pace": clean_times.median()})
                    except:
                        continue

            if pace_data:
                pace_df = pd.DataFrame(pace_data)
                df = df.merge(pace_df, on="Driver", how="left")
            else:
                df["avg_practice_pace"] = 90.0
        else:
            df["avg_practice_pace"] = 90.0

        # Calculate grid penalty
        if "GridPosition" in results.columns:
            grid_pos = pd.to_numeric(results["GridPosition"], errors='coerce')
            df["grid_penalty"] = (grid_pos - df["qualifying_position"]).fillna(0).clip(lower=0)
        else:
            df["grid_penalty"] = 0

        df["Year"] = year
        df["RaceName"] = race_name
        df["RaceDate"] = race_date

        return df

    def get_prediction_data(self, year: int, gp: str) -> Optional[pd.DataFrame]:
        """Get data for prediction (qualifying and practice)."""
        logging.info(f"Loading prediction data for {year} {gp}...")

        # Get qualifying
        quali_session = self.get_session(year, gp, "Qualifying")
        if not quali_session or not hasattr(quali_session, 'results'):
            return None

        quali_results = quali_session.results
        df = pd.DataFrame({
            "Driver": quali_results["Abbreviation"],
            "Team": quali_results["TeamName"],
            "qualifying_position": pd.to_numeric(quali_results["Position"], errors='coerce')
        })

        # Get practice pace
        fp2_session = self.get_session(year, gp, "FP2")
        if fp2_session and hasattr(fp2_session, 'laps') and not fp2_session.laps.empty:
            pace_data = []
            for driver in df["Driver"].unique():
                driver_laps = fp2_session.laps[fp2_session.laps["Driver"] == driver]
                if len(driver_laps) >= 3:
                    try:
                        lap_times = driver_laps["LapTime"].dt.total_seconds().dropna()
                        if len(lap_times) >= 3:
                            q25, q75 = lap_times.quantile([0.25, 0.75])
                            clean_times = lap_times[(lap_times >= q25) & (lap_times <= q75)]
                            if len(clean_times) > 0:
                                pace_data.append({"Driver": driver, "avg_practice_pace": clean_times.median()})
                    except:
                        continue

            if pace_data:
                pace_df = pd.DataFrame(pace_data)
                df = df.merge(pace_df, on="Driver", how="left")

        df["avg_practice_pace"] = df["avg_practice_pace"].fillna(df["avg_practice_pace"].median())
        df["grid_penalty"] = 0  # No penalty unless specified

        return df


class SimpleFeatureEngineer:
    """Simple feature engineering for last 4 races."""

    def __init__(self):
        self.scaler = StandardScaler()

    def engineer_training_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features from training data."""
        if df.empty:
            return df

        df = df.copy()
        df["RaceDate"] = pd.to_datetime(df["RaceDate"])
        df = df.sort_values(by=["RaceDate", "Driver"]).reset_index(drop=True)

        # Recent form (average finish position in last 3 races)
        df["recent_form"] = df.groupby("Driver")["race_position"].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean().shift(1).fillna(10)
        )

        # Team strength (team's average points per race)
        df["team_strength"] = df.groupby("Team")["race_points"].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean().shift(1).fillna(0)
        )

        # Fill missing values
        for col in CORE_FEATURES:
            if col not in df.columns:
                df[col] = 0
            df[col] = df[col].fillna(0)

        return df

    def engineer_prediction_features(self, prediction_df: pd.DataFrame,
                                     historical_df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for prediction using historical context."""
        prediction_df = prediction_df.copy()

        if not historical_df.empty:
            # Get recent form from history - Fixed the groupby issue
            recent_form = historical_df.groupby("Driver")["race_position"].apply(
                lambda x: x.tail(3).mean()
            ).reset_index()
            recent_form.columns = ["Driver", "recent_form"]
            prediction_df = prediction_df.merge(recent_form, on="Driver", how="left")

            # Get team strength from history - Fixed the groupby issue
            team_strength = historical_df.groupby("Team")["race_points"].apply(
                lambda x: x.tail(3).mean()
            ).reset_index()
            team_strength.columns = ["Team", "team_strength"]
            prediction_df = prediction_df.merge(team_strength, on="Team", how="left")

        # Fill defaults
        prediction_df["recent_form"] = prediction_df["recent_form"].fillna(10)
        prediction_df["team_strength"] = prediction_df["team_strength"].fillna(5)

        for col in CORE_FEATURES:
            if col not in prediction_df.columns:
                prediction_df[col] = 0
            prediction_df[col] = prediction_df[col].fillna(0)

        return prediction_df

    def fit_transform(self, X_train: pd.DataFrame, X_test: pd.DataFrame):
        """Fit scaler and transform."""
        self.scaler.fit(X_train[CORE_FEATURES])

        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()

        X_train_scaled[CORE_FEATURES] = self.scaler.transform(X_train[CORE_FEATURES])
        X_test_scaled[CORE_FEATURES] = self.scaler.transform(X_test[CORE_FEATURES])

        return X_train_scaled, X_test_scaled

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features."""
        X_scaled = X.copy()
        if hasattr(self.scaler, 'mean_'):
            X_scaled[CORE_FEATURES] = self.scaler.transform(X[CORE_FEATURES])
        return X_scaled


class LightweightF1Predictor:
    """Lightweight F1 predictor using last 4 races."""

    def __init__(self):
        self.ingestor = LightweightF1Ingestor()
        self.feature_engineer = SimpleFeatureEngineer()
        self.model = None
        self.metrics = {}

    def train(self, year: int, n_races: int = 4):
        """Train model on last N races."""
        logging.info(f"Training on last {n_races} races from {year}...")

        # Load data
        data = self.ingestor.load_last_n_races(year, n_races)
        if data.empty:
            raise ValueError("No training data loaded!")

        # Engineer features
        data = self.feature_engineer.engineer_training_features(data)
        data["is_winner"] = (data["race_position"] == 1).astype(int)

        # Prepare training data
        X = data[CORE_FEATURES]
        y = data["is_winner"]
        groups = data["RaceName"].astype('category').cat.codes

        # Scale features
        X_scaled = self.feature_engineer.fit_transform(X, X)[0]

        # Train model
        logging.info("Training LightGBM model...")

        # Group counts for ranking
        unique_groups = np.unique(groups)
        group_counts = [np.sum(groups == g) for g in unique_groups]

        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=15,
            max_depth=4,
            min_child_samples=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )

        self.model.fit(X_scaled, y, group=group_counts)

        # Calculate simple metrics
        predictions = self.model.predict(X_scaled)
        data["predicted_score"] = predictions

        correct_predictions = 0
        total_races = 0

        for race_name, race_group in data.groupby("RaceName"):
            race_data = race_group.copy()
            true_winner = race_data[race_data["race_position"] == 1]["Driver"].values
            predicted_winner = race_data.nlargest(1, "predicted_score")["Driver"].values

            if len(true_winner) > 0 and len(predicted_winner) > 0:
                if true_winner[0] == predicted_winner[0]:
                    correct_predictions += 1
                total_races += 1

        accuracy = correct_predictions / total_races if total_races > 0 else 0
        self.metrics = {
            "training_accuracy": accuracy,
            "training_races": total_races,
            "api_calls_used": self.ingestor.api_call_count
        }

        logging.info(f"Training complete! Accuracy: {accuracy:.1%} on {total_races} races")
        logging.info(f"API calls used: {self.ingestor.api_call_count}")

    def predict(self, year: int, gp: str, explain: bool = True, top_k: int = 5) -> Dict[str, Any]:
        """Predict race winner."""
        if self.model is None:
            raise ValueError("Model not trained! Call train() first.")

        logging.info(f"Predicting winner for {year} {gp}...")

        # Get historical context (last 4 races)
        historical_df = self.ingestor.load_last_n_races(year, 4)
        if not historical_df.empty:
            historical_df = self.feature_engineer.engineer_training_features(historical_df)

        # Get current race data
        prediction_df = self.ingestor.get_prediction_data(year, gp)
        if prediction_df is None or prediction_df.empty:
            raise ValueError("Could not load prediction data!")

        # Engineer features
        prediction_df = self.feature_engineer.engineer_prediction_features(
            prediction_df, historical_df
        )

        # Make predictions
        X = prediction_df[CORE_FEATURES]
        X_scaled = self.feature_engineer.transform(X)

        predictions = self.model.predict(X_scaled)
        prediction_df["predicted_score"] = predictions
        prediction_df["predicted_prob"] = calculate_softmax(predictions)

        # Sort results
        prediction_df = prediction_df.sort_values(by="predicted_prob", ascending=False).reset_index(drop=True)

        # Build output
        output = {
            "year": year,
            "grand_prix": gp,
            "predicted_winner": prediction_df.iloc[0]["Driver"],
            "predicted_winner_team": prediction_df.iloc[0]["Team"],
            "win_probability": float(prediction_df.iloc[0]["predicted_prob"]),
            "top_predictions": [
                {
                    "position": i + 1,
                    "driver": row["Driver"],
                    "team": row["Team"],
                    "win_probability": float(row["predicted_prob"]),
                    "qualifying_position": int(row["qualifying_position"])
                }
                for i, (_, row) in enumerate(prediction_df.head(top_k).iterrows())
            ],
            "api_calls_used": self.ingestor.api_call_count,
            "model_metrics": self.metrics,
            "top_k": top_k
        }

        # Add explanation
        if explain:
            winner = prediction_df.iloc[0]
            explanation = []

            if winner["qualifying_position"] <= 3:
                explanation.append(f"front row start (P{int(winner['qualifying_position'])})")

            if winner["recent_form"] <= 5:
                explanation.append("excellent recent form")
            elif winner["recent_form"] <= 10:
                explanation.append("solid recent form")

            if winner["team_strength"] > prediction_df["team_strength"].median():
                explanation.append("strong team performance")

            output["explanation"] = {
                "narrative": f"{winner['Driver']} predicted to win based on: " +
                             ", ".join(explanation) if explanation else "competitive package",
                "key_factors": {
                    "qualifying_position": int(winner["qualifying_position"]),
                    "recent_form": round(float(winner["recent_form"]), 2),
                    "team_strength": round(float(winner["team_strength"]), 2),
                    "practice_pace": round(float(winner["avg_practice_pace"]), 2)
                }
            }

        return output

    def save_model(self, filepath: Path):
        """Save model."""
        if self.model is None:
            raise ValueError("No model to save!")

        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_engineer': self.feature_engineer,
            'metrics': self.metrics
        }, filepath)
        logging.info(f"Model saved to {filepath}")

    def load_model(self, filepath: Path):
        """Load model."""
        if not filepath.exists():
            raise FileNotFoundError(f"Model not found: {filepath}")

        data = joblib.load(filepath)
        self.model = data['model']
        self.feature_engineer = data['feature_engineer']
        self.metrics = data.get('metrics', {})
        logging.info(f"Model loaded from {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Lightweight F1 Winner Predictor")
    parser.add_argument("--year", type=int, required=True, help="Year")
    parser.add_argument("--gp", type=str, required=True, help="Grand Prix name")
    parser.add_argument("--train", action="store_true", help="Train model")
    parser.add_argument("--explain", action="store_true", help="Add explanation")
    parser.add_argument("--save-model", type=str, help="Save model path")
    parser.add_argument("--load-model", type=str, help="Load model path")
    parser.add_argument("--n-races", type=int, default=4, help="Number of races for training")
    # Accept both formats for top-k
    parser.add_argument("--top-k", "--top_k", type=int, default=5, help="Number of top predictions to show")

    args = parser.parse_args()

    predictor = LightweightF1Predictor()

    # Load pre-trained model
    if args.load_model:
        try:
            predictor.load_model(Path(args.load_model))
            logging.info("Model loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
            return

    # Train model
    if args.train:
        try:
            predictor.train(args.year, args.n_races)
            if args.save_model:
                predictor.save_model(Path(args.save_model))
        except Exception as e:
            logging.error(f"Training failed: {e}")
            return

    # Make prediction
    if predictor.model is None:
        logging.error("No model available! Use --train or --load-model")
        return

    try:
        # Access the top_k value (argparse converts hyphens to underscores)
        results = predictor.predict(args.year, args.gp, args.explain, args.top_k)

        # Print results
        print("\n" + "=" * 60)
        print(f"F1 RACE WINNER PREDICTION - {args.year} {args.gp}")
        print("=" * 60)

        print(f"\nPREDICTED WINNER: {results['predicted_winner']} ({results['predicted_winner_team']})")
        print(f"Win Probability: {results['win_probability'] * 100:.1f}%")

        print(f"\nTOP {args.top_k} PREDICTIONS:")
        print("-" * 60)
        for pred in results['top_predictions']:
            print(f"  {pred['position']}. {pred['driver']:<3} ({pred['team']:<20}) "
                  f"- {pred['win_probability'] * 100:5.1f}% (Grid P{pred['qualifying_position']})")

        if args.explain and 'explanation' in results:
            print("\nPREDICTION EXPLANATION:")
            print("-" * 60)
            print(results['explanation']['narrative'])
            print("\nKey Factors:")
            for key, value in results['explanation']['key_factors'].items():
                print(f"  {key.replace('_', ' ').title()}: {value}")

        print("\nMODEL INFO:")
        print("-" * 60)
        print(f"Training Accuracy: {results['model_metrics'].get('training_accuracy', 0):.1%}")
        print(f"Training Races: {results['model_metrics'].get('training_races', 0)}")
        print(f"Total API Calls: {results['api_calls_used']}")
        print("=" * 60)

        # Save results
        output_dir = Path("outputs") / f"{args.year}_{args.gp.replace(' ', '_')}"
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / "prediction.json", "w") as f:
            json.dump(results, f, indent=4, default=str)

        logging.info(f"Results saved to {output_dir}/")

    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()