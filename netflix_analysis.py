#Netflix Movies and TV Shows - midterm project

import calendar
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

#folder of this script (falls back to the current folder in a notebook)
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

RED = "#E50914"
BLACK = "#221F1F"
COLORS = {"Movie": RED, "TV Show": BLACK}


def save_plot(fig, name):
    # save the figure as png and show it
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / name, dpi=150, bbox_inches="tight")
    plt.show()


def count_items(series, exclude=()):
    # country and listed_in have several values separated by commas, so split them first
    items = series.dropna().str.split(",").explode().str.strip()
    items = items[~items.isin(exclude)]
    return items.value_counts()

#1. EDA 

#load the data
df = pd.read_csv(BASE_DIR / "netflix_titles.csv")

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst rows:")
print(df.head())

# data types and non-null counts
print("\nInfo:")
df.info()

# summary statistics for all columns
print("\nSummary statistics:")
print(df.describe(include="all").T)

# missing values
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
print("\nMissing values:")
print(pd.DataFrame({"missing": missing, "percent": missing_pct}).sort_values("missing", ascending=False))

# duplicate rows
print("\nDuplicate rows:", df.duplicated().sum())

# a few rows have a runtime like "74 min" in the rating column
bad_rating = df["rating"].astype(str).str.contains("min", na=False)
print("Rows with a duration in the rating column:", bad_rating.sum())

print("\nFindings:")
print(f"- the dataset has {df.shape[0]} titles and {df.shape[1]} columns")
print("- most columns are text, only release_year is numeric")
print("- director, cast, country, date_added and rating have missing values")
print("- director, cast and country can contain several names, so they need to be split")
print("- date_added is stored as text, so it has to be converted to a date")

# plot 1: movies vs tv shows
type_counts = df["type"].value_counts()
type_pct = (type_counts / type_counts.sum() * 100).round(1)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(type_counts.index, type_counts.values, color=[COLORS[t] for t in type_counts.index])
for i, v in enumerate(type_counts.values):
    axes[0].text(i, v + 50, str(v), ha="center")
axes[0].set_title("Number of titles by type")
axes[0].set_xlabel("Type")
axes[0].set_ylabel("Number of titles")

axes[1].pie(type_counts.values, labels=type_counts.index, autopct="%1.1f%%",
            colors=[COLORS[t] for t in type_counts.index], startangle=90,
            textprops={"color": "white", "fontweight": "bold"})
axes[1].set_title("Percentage of movies and TV shows")

save_plot(fig, "01_movies_vs_tv_shows.png")

print("Movies:", type_counts.get("Movie", 0), f"({type_pct.get('Movie', 0)}%)")
print("TV Shows:", type_counts.get("TV Show", 0), f"({type_pct.get('TV Show', 0)}%)")
print("Findings:")
print(f"- there are about {type_counts['Movie'] / type_counts['TV Show']:.1f} movies for every TV show")
print("- this counts titles, not hours, and one TV show can have many hours of episodes")

# plot 2: titles added per year 
dates = pd.to_datetime(df["date_added"].str.strip(), format="%B %d, %Y", errors="coerce")
ok = dates.notna()
added_by_year = pd.crosstab(dates[ok].dt.year.astype(int), df.loc[ok, "type"])

fig, ax = plt.subplots(figsize=(11, 5.5))
for t in added_by_year.columns:
    ax.plot(added_by_year.index, added_by_year[t], marker="o", color=COLORS[t], label=t)
ax.set_title("Titles added to Netflix per year")
ax.set_xlabel("Year added")
ax.set_ylabel("Number of titles")
ax.set_xticks(added_by_year.index)
ax.tick_params(axis="x", rotation=45)
ax.legend(title="Type")
save_plot(fig, "02_content_added_over_time.png")

total_by_year = added_by_year.sum(axis=1)
print("Peak year:", total_by_year.idxmax(), "with", total_by_year.max(), "titles")
print("Findings:")
print(f"- {total_by_year[total_by_year.index >= 2016].sum() / total_by_year.sum() * 100:.1f}% of the titles were added in 2016 or later")
print(f"- movies peaked in {added_by_year['Movie'].idxmax()}, TV shows in {added_by_year['TV Show'].idxmax()}")
print("- the last year in the data is not a full year, and 2020 was affected by covid, so the drop at the end should be read carefully")

# plot 3: top 10 countries 
top_countries = count_items(df["country"]).head(10)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x=top_countries.values, y=top_countries.index, color=RED, ax=ax)
ax.set_title("Top 10 countries by number of titles")
ax.set_xlabel("Number of titles")
ax.set_ylabel("Country")
save_plot(fig, "03_top_10_countries.png")

known = df["country"].notna().sum()
print("Top 10 countries:")
print(top_countries)
print("Findings:")
print(f"- {top_countries.index[0]} is first with {top_countries.iloc[0]} titles ({top_countries.iloc[0] / known * 100:.1f}% of titles with a country)")
print(f"- the next ones are {top_countries.index[1]} and {top_countries.index[2]}")
print(f"- {df['country'].isna().sum()} titles have no country and are not in this plot")

# plot 4: ratings 
ratings = df["rating"].dropna()
ratings = ratings[~ratings.str.contains("min")]
rating_counts = ratings.value_counts()

fig, ax = plt.subplots(figsize=(11, 5.5))
sns.barplot(x=rating_counts.index, y=rating_counts.values, color=RED, ax=ax)
ax.set_title("Distribution of ratings")
ax.set_xlabel("Rating")
ax.set_ylabel("Number of titles")
ax.tick_params(axis="x", rotation=45)
save_plot(fig, "04_rating_distribution.png")

adult = rating_counts.reindex(["TV-MA", "R", "NC-17"]).fillna(0).sum() / rating_counts.sum() * 100
print("Findings:")
print(f"- most common rating is {rating_counts.index[0]} ({rating_counts.iloc[0]} titles), then {rating_counts.index[1]} ({rating_counts.iloc[1]})")
print(f"- TV-MA, R and NC-17 together are {adult:.1f}% of the titles, so Netflix mostly targets teens and adults")
print("- ratings for small kids (TV-Y, TV-Y7, TV-G, G) are a small part of the data")

# plot 5: top 10 genres
top_genres = count_items(df["listed_in"]).head(10)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x=top_genres.values, y=top_genres.index, color=BLACK, ax=ax)
ax.set_title("Top 10 genres")
ax.set_xlabel("Number of titles")
ax.set_ylabel("Genre")
save_plot(fig, "05_top_10_genres.png")

print("Top 10 genres:")
print(top_genres)
print("Findings:")
print(f"- the most frequent genre is {top_genres.index[0]}, then {top_genres.index[1]} and {top_genres.index[2]}")
print("- one title can have several genres, so the counts overlap and should not be added up")

#2. Data cleaning 

df_clean = df.copy()
rows_before = len(df_clean)

# director, cast and country: fill with "Unknown" so I don't lose all those rows
for col in ["director", "cast", "country"]:
    print(f"Filling {df_clean[col].isna().sum()} missing values in {col}")
    df_clean[col] = df_clean[col].fillna("Unknown")

# the wrong ratings become NaN
wrong = df_clean["rating"].astype(str).str.contains("min", na=False)
print("Wrong ratings set to NaN:", wrong.sum())
df_clean.loc[wrong, "rating"] = np.nan

# drop rows with missing date_added or rating 
print("Missing date_added:", df_clean["date_added"].isna().sum())
print("Missing rating (including the wrong ones):", df_clean["rating"].isna().sum())
n = len(df_clean)
df_clean = df_clean.dropna(subset=["date_added", "rating"])
print("Rows dropped:", n - len(df_clean))

# remove spaces from date_added and convert it to datetime
df_clean["date_added"] = df_clean["date_added"].str.strip()
df_clean["date_added"] = pd.to_datetime(df_clean["date_added"], format="%B %d, %Y", errors="coerce")
print("Dates that could not be converted:", df_clean["date_added"].isna().sum())
df_clean = df_clean.dropna(subset=["date_added"])

# remove exact duplicates
print("Duplicates removed:", df_clean.duplicated().sum())
df_clean = df_clean.drop_duplicates().reset_index(drop=True)

# check that everything is clean
print("\nNulls after cleaning:")
print(df_clean.isnull().sum())
print("Duplicates left:", df_clean.duplicated().sum())
print("date_added dtype:", df_clean["date_added"].dtype)

key_cols = ["director", "cast", "country", "date_added", "rating"]
print("No nulls in the cleaned columns:", df_clean[key_cols].isnull().sum().sum() == 0)
print("No duplicates:", df_clean.duplicated().sum() == 0)

print("\nFindings:")
print(f"- rows before: {rows_before}, after: {len(df_clean)} ({rows_before - len(df_clean)} removed, {(rows_before - len(df_clean)) / rows_before * 100:.2f}%)")
print("- almost all the data is kept, because I filled the text columns instead of dropping rows")
print("- date_added is now a real date, so I can take the year and month from it")

#3. Feature engineering 

df_fe = df_clean.copy()

# year and month from date_added
df_fe["year_added"] = df_fe["date_added"].dt.year
df_fe["month_added"] = df_fe["date_added"].dt.month

# years between release and arrival on Netflix
age = df_fe["year_added"] - df_fe["release_year"]
n_negative = (age < 0).sum()
df_fe["content_age_at_addition"] = age.clip(lower=0)
print("Negative ages set to 0:", n_negative)

# duration is "90 min" for movies and "2 Seasons" for TV shows, so take the number out
number = pd.to_numeric(df_fe["duration"].str.extract(r"(\d+)")[0], errors="coerce")
df_fe["movie_duration_min"] = number.where(df_fe["type"] == "Movie")
df_fe["tv_seasons"] = number.where(df_fe["type"] == "TV Show")

# number of actors and number of genres (cast_count is 0 when the cast is Unknown)
df_fe["cast_count"] = df_fe["cast"].apply(lambda x: 0 if x == "Unknown" else len(x.split(",")))
df_fe["genre_count"] = df_fe["listed_in"].str.split(",").str.len()

new_cols = ["year_added", "month_added", "content_age_at_addition",
            "movie_duration_min", "tv_seasons", "cast_count", "genre_count"]
print("\nNew columns:")
print(df_fe[["type", "title"] + new_cols].head(10))
print(df_fe[new_cols].describe().T)

# save the cleaned data
df_fe.to_csv(BASE_DIR / "netflix_cleaned.csv", index=False)

# summary of the new features
median_age = df_fe["content_age_at_addition"].median()
within_year = (df_fe["content_age_at_addition"] <= 1).mean() * 100
age_by_type = df_fe.groupby("type")["content_age_at_addition"].median()
busiest_month = df_fe["month_added"].value_counts().idxmax()
one_season = (df_fe["tv_seasons"] == 1).sum() / df_fe["tv_seasons"].notna().sum() * 100
no_cast = (df_fe["cast_count"] == 0).mean() * 100

print("\nAverage cast and genre count by type:")
print(df_fe.groupby("type")[["cast_count", "genre_count"]].mean().round(2))
print("\nFindings:")
print(f"- most titles are added in {calendar.month_name[busiest_month]}")
print(f"- the median title is added {median_age:.0f} year(s) after its release, and {within_year:.1f}% within a year")
print("- median age by type:", ", ".join(f"{t}: {v:.0f}" for t, v in age_by_type.items()))
print(f"- {one_season:.1f}% of TV shows have only 1 season (max is {int(df_fe['tv_seasons'].max())})")
print(f"- {no_cast:.1f}% of titles have no cast listed (documentaries, stand-up...)")

# plot 6: movie runtime
runtime = df_fe["movie_duration_min"].dropna()
q1, med, q3 = runtime.quantile([0.25, 0.5, 0.75])

fig, ax = plt.subplots(figsize=(10, 5.5))
sns.histplot(runtime, bins=40, kde=True, color=RED, ax=ax)
ax.axvline(med, color=BLACK, linestyle="--", label=f"Median: {med:.0f} min")
ax.set_title("Movie runtime distribution")
ax.set_xlabel("Duration (minutes)")
ax.set_ylabel("Number of movies")
ax.legend()
save_plot(fig, "06_movie_runtime_distribution.png")

print("Findings:")
print(f"- median runtime is {med:.0f} min, and half of the movies are between {q1:.0f} and {q3:.0f} min")
print(f"- shortest is {runtime.min():.0f} min and longest is {runtime.max():.0f} min")
print(f"- {(runtime < 60).sum()} titles are under 60 min and {(runtime > 180).sum()} are over 3 hours")
print("- the distribution has a long tail on the right, so the median is better than the mean")

# plot 7: how many years after release titles are added 
recent = df_fe[df_fe["content_age_at_addition"] <= 30]

fig, ax = plt.subplots(figsize=(11, 5.5))
sns.histplot(data=recent, x="content_age_at_addition", hue="type", bins=range(0, 32),
             stat="percent", common_norm=False, alpha=0.6, palette=COLORS, ax=ax)
for t, m in age_by_type.items():
    ax.axvline(m, color=COLORS[t], linestyle="--")
ax.set_title("Content age when added to Netflix")
ax.set_xlabel("Years between release and addition (dashed line = median)")
ax.set_ylabel("Percent of titles of each type")
save_plot(fig, "07_content_age_at_addition.png")

print("Findings:")
print(f"- overall median is {median_age:.0f} year(s); by type:", ", ".join(f"{t}: {v:.0f}" for t, v in age_by_type.items()))
print("- many titles are new (added within 1-2 years), but there is a long tail of old licensed titles")
print(f"- {len(df_fe) - len(recent)} titles older than 30 years are not shown in the plot")


#4. Final conclusions

movie_pct = (df_fe["type"] == "Movie").mean() * 100

per_year = df_fe.groupby("year_added").size()
peak_year = per_year.idxmax()
base_year = 2015 if 2015 in per_year.index else per_year.index.min()

countries = count_items(df_fe["country"], exclude=["Unknown"])
known = (df_fe["country"] != "Unknown").sum()

rating_pct = df_fe["rating"].value_counts() / len(df_fe) * 100
adult_pct = df_fe["rating"].isin(["TV-MA", "R"]).mean() * 100
genres = count_items(df_fe["listed_in"])

print("FINAL CONCLUSIONS")
print("=" * 60)

print(f"""
1. The catalogue has more movies than TV shows.
   Movies are {movie_pct:.1f}% of the titles and TV shows {100 - movie_pct:.1f}%.
   {one_season:.1f}% of the TV shows have only one season.

2. Netflix grew fast and then slowed down.
   The most titles were added in {peak_year} ({per_year.max()} titles), about
   {per_year.max() / per_year.loc[base_year]:.1f} times the number in {base_year}.
   The final year is not complete and 2020 was affected by covid.

3. The US has the most titles, but the content is international.
   Top countries: {countries.index[0]} ({countries.iloc[0]} titles, {countries.iloc[0] / known * 100:.1f}% of titles with a country),
   {countries.index[1]} ({countries.iloc[1]}) and {countries.index[2]} ({countries.iloc[2]}).
   The top genres are {genres.index[0]} and {genres.index[1]}.

4. The content is mostly for teens and adults.
   The most common ratings are {rating_pct.index[0]} ({rating_pct.iloc[0]:.1f}%) and {rating_pct.index[1]} ({rating_pct.iloc[1]:.1f}%).
   TV-MA and R together are {adult_pct:.1f}% of the titles.

5. Netflix has both new and older titles.
   The median title is added {median_age:.0f} year(s) after release and {within_year:.1f}% are added within a year.
   The median movie is {med:.0f} minutes long, and {no_cast:.1f}% of titles have no cast listed.
""")

print("Limits: the data is a snapshot, the counts are titles (not viewing time),")
print("and country/genre counts overlap because titles can have more than one.")