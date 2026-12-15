import time
import pandas as pd
from nba_api.stats.static import teams
from nba_api.stats.endpoints import shotchartdetail

frames = []
for t in teams.get_teams():
    df = shotchartdetail.ShotChartDetail(
        team_id=t['id'], player_id=0,
        season_nullable="2025-26",
        season_type_all_star="Regular Season",
        context_measure_simple="FGA",
        timeout=120,
    ).get_data_frames()[0]
    frames.append(df)
    print(t["abbreviation"], len(df))
    time.sleep(1.5)  

shots = pd.concat(frames, ignore_index=True)
shots.to_csv("data/shots_2025_26.csv", index=False)
print(shots.shape)


