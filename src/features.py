
import numpy as np
import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()


    df["distance"] = np.sqrt(df.LOC_X**2 + df.LOC_Y**2)/10
    df["angle"] = np.abs(np.degrees(np.arctan2(df.LOC_X, df.LOC_Y)))

    df["is_three"] = (df.SHOT_TYPE == "3PT Field Goal").astype(int)
    df["secs_left"] = df["MINUTES_REMAINING"] * 60 + df["SECONDS_REMAINING"]
    df["is_overtime"] = (df["PERIOD"] > 4).astype(int)

    counts = df.ACTION_TYPE.value_counts()
    rare = counts[counts < 500].index
    df["action"]= df.ACTION_TYPE.where(~df.ACTION_TYPE.isin(rare), "OTHER")

    df = df[df.distance <= 40]

    keep = ["GAME_ID","PLAYER_ID", "PLAYER_NAME", "SHOT_MADE_FLAG", "distance", "angle", "is_three", "secs_left","PERIOD", "is_overtime", "action", "SHOT_ZONE_BASIC", "LOC_X", "LOC_Y"]
    return df[keep].reset_index(drop=True)


