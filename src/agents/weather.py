import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.claude_cli_patches import model, CleanModelOutputMiddleware
from langchain.agents import create_agent
from langchain.tools import tool
from db import data_connection
from prompts import WEATHER_PROMPT
import json

# Shared thresholds every condition check below uses, so "rain" etc mean the
# same thing everywhere. Units match crash_weather (°F, inches, mph) --
# weather_era5 is in Kelvin/meters/m-per-second and gets converted below.
RAIN_THRESHOLD_INCHES = 0.01
HEAVY_RAIN_THRESHOLD_INCHES = 0.1
FREEZING_TEMP_F = 32
STRONG_WIND_GUST_MPH = 30

# One condition per row, checking the most severe match first (snow beats
# rain, rain beats wind) so each hour/crash gets exactly one label.
CRASH_WEATHER_CONDITION_SQL = f"""
CASE
    WHEN temp_f IS NULL THEN 'no weather data'
    WHEN snowfall_inches > 0 THEN 'snow'
    WHEN temp_f <= {FREEZING_TEMP_F} AND precip_inches >= {RAIN_THRESHOLD_INCHES} THEN 'freezing rain'
    WHEN precip_inches >= {HEAVY_RAIN_THRESHOLD_INCHES} THEN 'heavy rain'
    WHEN precip_inches >= {RAIN_THRESHOLD_INCHES} THEN 'rain'
    WHEN wind_gust_mph >= {STRONG_WIND_GUST_MPH} THEN 'strong wind'
    ELSE 'dry'
END
"""

# Same condition logic, but against weather_era5's raw units: Kelvin, meters
# of precipitation/snow, and wind speed in meters per second.
ERA5_CONDITION_SQL = f"""
CASE
    WHEN temp_2m_k IS NULL THEN 'no weather data'
    WHEN snowfall_m > 0 THEN 'snow'
    WHEN (temp_2m_k - 273.15) * 9.0 / 5.0 + 32 <= {FREEZING_TEMP_F}
         AND precipitation_m * 39.3701 >= {RAIN_THRESHOLD_INCHES} THEN 'freezing rain'
    WHEN precipitation_m * 39.3701 >= {HEAVY_RAIN_THRESHOLD_INCHES} THEN 'heavy rain'
    WHEN precipitation_m * 39.3701 >= {RAIN_THRESHOLD_INCHES} THEN 'rain'
    WHEN wind_gust_10m * 2.23694 >= {STRONG_WIND_GUST_MPH} THEN 'strong wind'
    ELSE 'dry'
END
"""


# Goes to the crash_weather table in the database and queries weather data for specific crash incidents to get weather on them
@tool
def get_weather_data(crash_id: str) -> str:
    """Gets weather data for a certain crash that happens at a time and gives info on what weather factors could have caused the crash from the table crash_weather in the database"""
    df_crash_weather = data_connection.sql_query(f"""
    SELECT *
    FROM crash_weather
    WHERE MstrRecNbrTxt = {crash_id};
    """)

    if df_crash_weather.empty:
        return "No crash with that id."
    if df_crash_weather["temp_f"].isna().all():
        return "This crash has no recorded weather -- try get_era5_data instead."

    crash_weather = df_crash_weather.to_dict()

    return json.dumps(crash_weather, default=str)

# Goes to era5 data incase if there is missing data in the crash_weather table
# Need to add 2026 data for this to be tested out
@tool
def get_era5_data(crash_id: str) -> str:
    """Use this tool incase the crash_weather table has missing values so you can reference from the era5 data"""

    # First query from collision table to get the crash time
    df_crash_data = data_connection.sql_query(f"""
    SELECT *
    FROM collision
    WHERE MstrRecNbrTxt = {crash_id};
    """)

    if df_crash_data.empty:
        return "No crash with that id."

    # Time is rounded so it can be searched up in era5 as the data is hourly
    crash_time=df_crash_data["CollisionDte"].iloc[0].round("h")

    # Era5 data is queried for that specific time with different coordiantes at that time
    df_era5_data = data_connection.sql_query(f"""
    SELECT *
    FROM weather_era5
    WHERE valid_time = '{crash_time}';
    """)

    # Coordinates of the crash are rounded to the closest value to era5 database
    rounded_lat = round(df_crash_data["LatDecimalNmb"].iloc[0] *4)/4
    rounded_long = round(df_crash_data["LongDecimalNmb"].iloc[0] *4)/4

    # Weather is filtered out based on the coordinates so time and coordinates match now
    crash_weather_data = df_era5_data[(df_era5_data["latitude"] == rounded_lat) & (df_era5_data["longitude"] == rounded_long)]

    if crash_weather_data.empty:
        return "No ERA5 weather found for this crash's time and location."

    return json.dumps(crash_weather_data, default=str)


def build_county_filter(county: str | None, table_alias: str) -> str:
    """
    One shared way to turn a plain county name into a crash_weather filter,
    used by both analysis tools below so they stay consistent.
    """
    if not county:
        return ""
    return f"""AND {table_alias}.CountyStateCde = (
        SELECT CountyStateCde FROM lookup_county
        WHERE lower(CountyNameTxt) = lower('{county}')
    )"""


@tool
def weather_severity(start_date: str, end_date: str, county: str = None) -> str:
    """
    For each weather condition seen in a date range (optionally one Tennessee
    county), returns the number of crashes and the percent that were fatal or
    suspected-serious-injury (InjuryClassCde 03 or 04).

    Dates are 'YYYY-MM-DD' text, inclusive of both ends. Compare the
    pct_fatal_or_serious column across conditions, not the raw crash counts --
    more crashes happen in common conditions simply because they are common.
    Treat any condition with a small crash count as uncertain.
    """
    county_filter = build_county_filter(county, "w")

    query = f"""
    SELECT
        {CRASH_WEATHER_CONDITION_SQL} AS weather,
        count(*) AS crashes,
        count(*) FILTER (
            WHERE EXISTS (
                SELECT 1 FROM persondetail p
                WHERE p.MstrRecNbrTxt = w.MstrRecNbrTxt
                AND p.InjuryClassCde IN ('03', '04')
            )
        ) AS fatal_or_serious_crashes
    FROM crash_weather w
    WHERE w.CollisionDte >= '{start_date}' AND w.CollisionDte < CAST('{end_date}' AS DATE) + 1
    {county_filter}
    GROUP BY weather
    ORDER BY crashes DESC
    """

    df = data_connection.sql_query(query)
    if df.empty:
        return "No crashes found for that period."

    df["pct_fatal_or_serious"] = (100.0 * df["fatal_or_serious_crashes"] / df["crashes"]).round(2)
    return df.to_csv(index=False)


@tool
def weather_vs_crashes(start_date: str, end_date: str, county: str = None) -> str:
    """
    For each weather condition in a date range (optionally one Tennessee
    county), compares the percent of hours that had that condition against the
    percent of crashes that happened in it, so you can tell whether a
    condition comes with more crashes than its share of hours would suggest.

    Dates are 'YYYY-MM-DD' text, inclusive of both ends. A county's weather is
    defined as the ERA5 grid points its own crashes were matched to.
    """
    county_filter = build_county_filter(county, "w")

    # Pick out which ERA5 grid points actually apply: statewide, that's every
    # grid point weather_era5 has; for one county, only the points that
    # county's own crashes were matched to.
    grid_filter = ""
    if county:
        grid_points = data_connection.sql_query(f"""
        SELECT DISTINCT era5_lat, era5_lon
        FROM crash_weather w
        WHERE w.CollisionDte >= '{start_date}' AND w.CollisionDte < CAST('{end_date}' AS DATE) + 1
        {county_filter}
        """)
        if grid_points.empty:
            return "No crashes (and so no matching weather grid points) found for that county and period."
        points_list = ", ".join(
            f"({row.era5_lat}, {row.era5_lon})" for row in grid_points.itertuples()
        )
        grid_filter = f"AND (latitude, longitude) IN ({points_list})"

    hours_by_condition = data_connection.sql_query(f"""
    SELECT {ERA5_CONDITION_SQL} AS weather, count(*) AS hours
    FROM weather_era5
    WHERE valid_time >= '{start_date}' AND valid_time < CAST('{end_date}' AS DATE) + 1
    {grid_filter}
    GROUP BY weather
    """)

    crashes_by_condition = data_connection.sql_query(f"""
    SELECT {CRASH_WEATHER_CONDITION_SQL} AS weather, count(*) AS crashes
    FROM crash_weather w
    WHERE w.CollisionDte >= '{start_date}' AND w.CollisionDte < CAST('{end_date}' AS DATE) + 1
    {county_filter}
    GROUP BY weather
    """)

    if hours_by_condition.empty or crashes_by_condition.empty:
        return "No data found for that period."

    hours_by_condition["pct_hours"] = (
        100.0 * hours_by_condition["hours"] / hours_by_condition["hours"].sum()
    ).round(2)
    crashes_by_condition["pct_crashes"] = (
        100.0 * crashes_by_condition["crashes"] / crashes_by_condition["crashes"].sum()
    ).round(2)

    # Outer-join so a condition present in only one side (e.g. no snow hours
    # but one stray snow-labeled crash) still shows up, as 0 on the other side.
    comparison = hours_by_condition.merge(crashes_by_condition, on="weather", how="outer").fillna(0)
    comparison["pct_point_diff"] = (comparison["pct_crashes"] - comparison["pct_hours"]).round(2)

    return comparison.sort_values("crashes", ascending=False).to_csv(index=False)


WEATHER_TOOLS = [get_weather_data, get_era5_data, weather_severity, weather_vs_crashes]

weather_agent = create_agent(
    model,
    system_prompt=WEATHER_PROMPT,
    tools=WEATHER_TOOLS,
    middleware=[CleanModelOutputMiddleware(tools=WEATHER_TOOLS)],
)

if __name__ == "__main__":
    weather_result = weather_agent.invoke(
        {"messages": [{"role": "user", "content": "What is the weather for crash_id 400422013?"}]}
    )
    print(weather_result)
