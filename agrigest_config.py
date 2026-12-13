from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"
SEED = 7
TARGET = "target_credit_received"
FEATURES = [
    "household_size", "head_age_years", "head_education_years",
    "num_crop_workers_adult", "member_agricultural_cooperative",
    "member_rotating_savings_credit_group", "any_owned_land",
    "grows_cotton_any_season", "n_distinct_crop_types_main_season",
    "log1p_reported_asset_value_fcfa",
    "log1p_reported_household_income_fcfa",
    "log1p_distance_to_passable_road_km",
]

def ensure_output():
    OUTPUT.mkdir(exist_ok=True)
    return OUTPUT
