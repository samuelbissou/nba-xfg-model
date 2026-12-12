from nba_api.stats.endpoints import shotchartdetail

shots = shotchartdetail.ShotChartDetail(
    team_id=0, player_id=0,
    season_nullable="2025-26",
    season_type_all_star="Regular Season",
    context_measure_simple="FGA",
    timeout=120,
).get_data_frames()[0]

shots.to_csv("data/shots_2025_26.csv", index=False)
print(shots.shape)