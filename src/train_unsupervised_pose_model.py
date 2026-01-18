from pathlib import Path
import sys
import pandas as pd
from unsupervised_utils import train_isoforest_for_sport, save_model, build_feature_matrix

BASE_DIR = Path(__file__).resolve().parents[1]
FEATURES_CSV = BASE_DIR / "data" / "pose_features.csv"

def main():
    if not FEATURES_CSV.exists():
        print("Missing pose features file:", FEATURES_CSV)
        sys.exit(1)

    df = pd.read_csv(FEATURES_CSV)
    df = df.dropna(subset=["mean_l","mean_r"])  # ensure valid rows

    # Train global model
    print("Training global IsolationForest on", len(df), "samples")
    model_g = train_isoforest_for_sport(df, sport=None)
    save_model(model_g, sport=None)
    print("Saved global unsupervised model")

    # Train per-sport if movement column exists
    if "movement" in df.columns:
        for sport, sdf in df.groupby(df["movement"].astype(str).str.lower().fillna("")):
            sname = sport.strip()
            if not sname:
                continue
            if len(sdf) < 3:
                print(f"Skip sport '{sname}': not enough samples ({len(sdf)})")
                continue
            print(f"Training sport model for '{sname}' on {len(sdf)} samples")
            model_s = train_isoforest_for_sport(sdf, sport=sname)
            save_model(model_s, sport=sname)
            print(f"Saved unsupervised model for '{sname}'")

if __name__ == "__main__":
    main()
