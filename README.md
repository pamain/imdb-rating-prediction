# Predicting IMDb Ratings from Film Characteristics

Author: Maina Macharia

## Business question

Can the basic facts known about a film before audiences see it (runtime, genre, release year, content labels and credits) predict its IMDb rating, and which of those facts matter most?

## Summary

* Combined 107 yearly files into one table of 107,000 films, cleaned it, and built a feature table of 65 inputs for 65,931 films released from 1960 onward.
* Compared a baseline, linear regression, random forest and gradient boosting on films the models had never seen.
* Gradient boosting performed best, with an average error of 0.721 rating points against 0.952 for a baseline that always guesses the average, and an R2 of 0.375.
* Runtime and genre were the strongest signals. Longer films and documentaries rate higher, and horror rates lower.
* Most of what decides a rating is not in this data, which is an honest limit of the project.

## Data

The source is the Kaggle dataset IMDb Movies by Year (1920 to 2026): https://www.kaggle.com/datasets/raedaddala/imdb-movies-by-year-1920-2026

It is a zip file with one CSV per year (107 files, 1920 to 2026) and a data dictionary describing 98 columns per film. Each year contributes exactly 1,000 films, and according to the data dictionary the films are ranked by US box office gross. This means the sample is the top 1,000 films per year by US gross, not every film made, so the findings describe films that were released commercially.

The dataset is large, so it is not stored in this repository. To reproduce the project, download the zip from the Kaggle link and extract it into a folder named `movies_data`.

## Approach

### 1. Combine and clean

* Loaded 36 of the 98 columns from each yearly file and combined them: 107,000 rows, all of type movie.
* Removed one duplicated film (a film listed under two years), leaving 106,999 rows.
* Filled two missing release years from the year of the search that returned the film. For 99.94% of films the two years are identical.

### 2. Choose the films for the model

Rating data is almost complete from 1960 onward (under 5% missing, and under 2% from the 1970s), but very sparse before that, so the rating model uses films released from 1960 with a rating present: 65,931 films.

### 3. Features (65 inputs)

| Group | Inputs |
|---|---|
| Numeric | runtime in minutes, release year, number of genres, cast size, number of plot keywords, adult flag |
| Genre | 21 yes or no columns, one for each genre appearing in at least 1,000 films |
| Release month | 12 months plus an unknown category |
| Parental guide | 5 columns (sex and nudity, violence, profanity, alcohol and drugs, frightening scenes), each with none, mild, moderate, severe and unknown |

Cleaning decisions:
* **Runtime:** a few extreme entries exist (the maximum was 51,420 minutes), so runtime is capped at 240 minutes, which affected 97 films.
* **Parental guide:** missing for 50% to 54% of films, so "unknown" is its own category instead of being filled with a typical value.
* **Small gaps:** missing runtime (1.6%) and cast size (0.6%) were filled with the median.

### 4. What was left out on purpose

The number of votes, the Metacritic score and the rating histogram were excluded as inputs. They are outcomes of the same audience reaction as the rating, so using them would leak the answer.

### 5. Train and test split

An 80/20 random split: 52,744 films for training and 13,187 for testing, with `random_state=42`. The test films were used only for scoring.

## Results

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (always the average rating) | 0.952 | 1.183 | -0.001 |
| Linear regression | 0.774 | 0.995 | 0.292 |
| Random forest | 0.726 | 0.945 | 0.361 |
| Gradient boosting | 0.721 | 0.935 | 0.375 |

MAE is the average miss in rating points. Gradient boosting misses by 0.721 points on average, about 24% less than the baseline, and explains 37.5% of the variation in ratings. The three real models improved steadily on one another, and the gap between random forest and gradient boosting is small.

![Prediction error on unseen films](images/model_comparison.png)

## What drives ratings

I measured permutation importance on the test films: shuffle one input and see how much the error grows.

![Feature importance](images/feature_importance.png)

The top inputs were runtime (error up 0.114 points when shuffled), the Documentary genre (0.064), release year (0.034), Drama (0.034), number of keywords (0.031), Horror (0.027), Animation (0.022) and Action (0.021).

Importance shows how much the model relied on an input, not which direction it pushes ratings. Plain averages show the direction:

| Runtime (minutes) | Films | Average rating |
|---|---|---|
| Under 80 | 5,774 | 5.72 |
| 80 to 90 | 14,923 | 5.62 |
| 90 to 100 | 19,543 | 5.86 |
| 100 to 120 | 16,609 | 6.33 |
| 120 to 150 | 6,558 | 6.71 |
| 150 to 240 | 2,524 | 6.84 |

![Average rating by runtime](images/rating_by_runtime.png)

| Genre | Films | Average rating with | Average rating without |
|---|---|---|---|
| Documentary | 4,067 | 7.08 | 5.96 |
| Drama | 36,922 | 6.24 | 5.77 |
| Horror | 7,991 | 5.25 | 6.14 |
| Animation | 1,867 | 6.60 | 6.02 |
| Action | 11,006 | 5.79 | 6.08 |
| Thriller | 13,523 | 5.77 | 6.10 |

By decade, average ratings fell from 6.11 in the 1960s to about 5.9 in the 1980s and 1990s, then rose to 6.21 in the 2010s and 6.17 in the 2020s.

## Limitations

* These are associations, not causes. Making a film longer will not raise its rating. Long films are often prestige productions, and documentaries attract self selected audiences.
* The sample is the top 1,000 films per year by US box office, so results may not apply to films outside that group.
* The parental guide is missing for about half of the films, and a missing entry mostly marks less visible films. Part of what the model learns from those columns is obscurity, not content. The number of plot keywords may act the same way, as a proxy for how much attention a film has received.
* Older films that are still rated and ranked are survivors that people kept watching, which can lift the averages of early decades.
* An R2 of 0.375 means the model is useful for understanding patterns but not for predicting an individual film's rating. The quality of the script, acting and direction are not in the data.
* The models use default settings and were not tuned.

## Possible next steps

* Build a box office model for films from 2000 to 2019 with a gross in US dollars, predicting the logarithm of worldwide gross.
* Tune the gradient boosting model and test whether it improves on the default settings.
* Add inputs from the credits (directors and cast) as long as they are built without leaking information from the rating.

## How to reproduce

1. Download the zip from the Kaggle link in the Data section and extract it into a folder named `movies_data`.
2. Run the notebook from top to bottom. All random steps use `random_state=42`.
3. The final model is saved as `rating_model.joblib`, and the list of its 65 input columns as `rating_model_columns.joblib`. New data must be prepared with the same columns in the same order before calling the model.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, joblib
