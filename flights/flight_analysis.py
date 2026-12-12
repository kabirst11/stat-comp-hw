import polars as pl

# Load the main flights dataset and treat "NA" as null
flights = pl.read_csv('pa-flights/flights.csv', null_values="NA")
print(flights.shape, flights.columns)
print(flights.head())


# Check which columns contain missing values
null_counts = flights.null_count().row(0, named=True)

for column, count in null_counts.items():
    if count > 0:
        print(column, count)


# Count likely canceled/diverted flights based on missing departure/arrival info
print(flights.select(
    pl.col("dep_time").is_null().sum().alias("no_departure"),

    (
        pl.col("dep_time").is_not_null()
        & pl.col("arr_time").is_null()
    ).sum().alias("departed_no_arrival"),

    (
        pl.col("dep_time").is_not_null()
        & pl.col("arr_time").is_not_null()
        & pl.col("tailnum").is_null()
    ).sum().alias("completed_no_tailnum")
)
)


# Keep only flights that actually departed and arrived
completed_flights = flights.filter(
    pl.col("dep_time").is_not_null() & pl.col("arr_time").is_not_null()
)

print(flights.shape)
print(completed_flights.columns)


# Check whether completed flights still have missing delay values
print(completed_flights.select(
    pl.col("dep_delay").is_null().sum().alias("missing_dep_delay"),
    pl.col("arr_delay").is_null().sum().alias("missing_arr_delay")
))


# Remove flights with missing arrival delay so delay analysis is complete
delay_flights = completed_flights.filter(pl.col("arr_delay").is_not_null())
print(delay_flights.shape)
print(completed_flights.shape[0] - delay_flights.shape[0])


# Select only the columns needed for route delay analysis
delay_data = delay_flights.select(
    pl.col("origin"),
    pl.col("dest"),
    pl.col("dep_delay"),
    pl.col("arr_delay"),
    pl.col("carrier"),
    pl.col("distance")
)

print(delay_data.head())


# Summarize average departure/arrival delay and flight count for each route
route_summary = delay_data.group_by(
    ["origin", "dest"]
).agg(
    pl.col("dep_delay").mean().alias("avg_dep_delay"),
    pl.col("arr_delay").mean().alias("avg_arr_delay"),
    pl.len().alias("num_flights")
)

print(route_summary.head())


# Sort routes from lowest to highest average arrival delay
route_summary = route_summary.sort("avg_arr_delay")
print(route_summary.head())
print(route_summary.tail())


# Find PHL-BOS flights in either direction with arrival delays over 2 hours
phil_bos_delays = delay_data.filter(
    (
        ((pl.col("origin") == "BOS") & (pl.col("dest") == "PHL"))
        | ((pl.col("dest") == "BOS") & (pl.col("origin") == "PHL"))
    )
    & (pl.col("arr_delay") > 120)
)

print(phil_bos_delays.head())
print(phil_bos_delays.shape)


# Add a boolean column identifying red-eye flights
flights_derived = delay_flights.with_columns(
    (
        (pl.col("dep_time") >= 2200)
        | (pl.col("dep_time") < 600)
    ).alias("red_eye")
)

print(
    flights_derived.select(
        "dep_time",
        "red_eye"
    ).filter(
        pl.col("red_eye")
    ).head(10)
)


# Add a categorical arrival-delay severity column
flights_derived = flights_derived.with_columns(
    pl.when(
        pl.col("arr_delay") <= 0
    ).then(
        pl.lit("none")
    ).when(
        (pl.col("arr_delay") > 0) & (pl.col("arr_delay") <= 30)
    ).then(
        pl.lit("minor")
    ).otherwise(
        pl.lit("major")
    ).alias("delay_severity")
)

print(
    flights_derived.select(
        "arr_delay",
        "delay_severity"
    ).head(20)
)


# Compute average ground speed in miles per hour
flights_derived = flights_derived.with_columns(
    (60 * pl.col("distance") / pl.col("air_time")).alias("ground_speed")
)

print(
    flights_derived.select(
        "red_eye",
        "delay_severity",
        "ground_speed"
    ).head()
)


# Compute average departure delay by carrier, worst to best
carrier_delays = flights_derived.group_by(
    "carrier"
).agg(
    pl.col("dep_delay").mean().alias("avg_dep_delay")
).sort(
    "avg_dep_delay",
    descending=True
)

print(carrier_delays)


# Load plane metadata for joining flights to aircraft information
planes = pl.read_csv(
    "pa-flights/planes.csv",
    null_values="NA"
)

print(planes.columns)
print(planes.head())


# Join each flight to its plane using tail number
flights_with_planes = flights_derived.join(
    planes,
    on="tailnum",
    how="left"
)

print(
    flights_with_planes.select(
        "tailnum",
        "ground_speed",
        "type",
        "engine",
        "speed",
        "engines"
    ).head()
)


# Summarize average ground speed by plane characteristics
plane_speed_summary = flights_with_planes.group_by(
    ["type", "engine", "speed", "engines"]
).agg(
    pl.col("ground_speed").mean().alias("avg_ground_speed")
)


# Remove rows where plane type information was unavailable
plane_speed_summary = plane_speed_summary.filter(
    pl.col("type").is_not_null()
)

print(plane_speed_summary.head(20))


# Load airport metadata
airports = pl.read_csv(
    "pa-flights/airports.csv",
    null_values="NA"
)

print(airports.columns)
print(airports.head())


# Inspect unique origin and destination airport codes
print(flights.select("origin").unique().sort("origin"))
print(flights.select("dest").unique().sort("dest"))


# Compute monthly flight counts and average distance for PA origin airports
monthly_pa = flights.group_by(
    ["origin", "month"]
).agg(
    pl.len().alias("number_of_flights"),
    pl.col("distance").mean().alias("average_distance")
).sort(
    ["origin", "month"]
)

print(monthly_pa.head(20))


# Load airline names so carrier codes can be replaced with readable names
airlines = pl.read_csv(
    "pa-flights/airlines.csv",
    null_values="NA"
)

print(airlines.columns)
print(airlines.head())


# Join carrier delay summary with full airline names
carrier_delays_named = carrier_delays.join(
    airlines,
    on="carrier",
    how="left"
)

print(carrier_delays_named)


# Build an airport lookup table for origins with renamed columns
origin_airports = airports.select(
    pl.col("faa").alias("origin"),
    pl.col("name").alias("origin_airport_name"),
    pl.col("tzone").alias("origin_timezone")
)


# Build a separate airport lookup table for destinations
destination_airports = airports.select(
    pl.col("faa").alias("dest"),
    pl.col("name").alias("dest_airport_name"),
    pl.col("tzone").alias("dest_timezone")
)


# Join airport information onto both the origin and destination
flights_with_airports = flights_derived.join(
    origin_airports,
    on="origin",
    how="left"
).join(
    destination_airports,
    on="dest",
    how="left"
)

print(
    flights_with_airports.select(
        "origin",
        "origin_airport_name",
        "origin_timezone",
        "dest",
        "dest_airport_name",
        "dest_timezone"
    ).head()
)

# Count flights for every origin-destination route
route_counts = flights.group_by(
    ["origin", "dest"]
).agg(
    pl.len().alias("num_flights")
)

# Pivot route counts into an origin-by-destination matrix
origin_dest_matrix = route_counts.pivot(
    values="num_flights",
    index="origin",
    on="dest"
)

print(origin_dest_matrix)

# Compare red-eye and non-red-eye flights using average delays
red_eye_summary = flights_derived.group_by(
    "red_eye"
).agg(
    pl.len().alias("number_of_flights"),
    pl.col("dep_delay").mean().alias("avg_dep_delay"),
    pl.col("arr_delay").mean().alias("avg_arr_delay")
)

print(red_eye_summary)


# Interpret the red-eye comparison
'''
I compared red-eye and non-red-eye flights to see whether overnight
flights experienced larger delays. Red-eye flights had substantially higher average delays:
about 28.4 minutes at departure and 21.6 minutes at arrival, compared with about 8.5 minutes at departure
and 3.4 minutes at arrival for non-red-eye flights. In this dataset, red-eye flights therefore appear to be considerably
more delay-prone,
although there are far fewer red-eye flights than non-red-eye flights.
'''