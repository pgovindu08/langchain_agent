import duckdb
from datetime import datetime

db=duckdb.connect("/Users/pranavgovindu/College/Research/Summer Research/langchain_workflow/crash_reports_2023_2026.duckdb", read_only=True)
cursor=db.cursor()
crash_table=cursor.execute(f""" 
    SELECT *
    FROM collision
    WHERE MstrRecNbrTxt = 400025404;
    """)
df_crash = crash_table.fetch_df()

crash_time=df_crash["CollisionDte"].iloc[0].round("h")
print(crash_time)

weather_table=cursor.execute(f"""
    SELECT *
    FROM weather_era5
    WHERE valid_time = '{crash_time}';
""")
df_weather=weather_table.fetchdf()

era5_data=df_weather.to_csv("era5_data.csv", index=False)

# print(df_crash)
rounded_lat = round(df_crash["LatDecimalNmb"].iloc[0] *4)/4
rounded_long = round(df_crash["LongDecimalNmb"].iloc[0] *4)/4

print(rounded_lat)
print(rounded_long)

df_crash_weather = df_weather[(df_weather["latitude"] == rounded_lat) & (df_weather["longitude"] == rounded_long)]
print(df_crash_weather)

# crash_weather = cursor.execute("""
# SELECT * FROM crash_weather LIMIT 10;
# """)

# crash_csv=crash_weather.fetch_df().to_csv("crash_weather.csv", index=False)