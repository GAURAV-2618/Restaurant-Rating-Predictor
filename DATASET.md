# Dataset documentation

Directly measured from the supplied Dataset.csv: 9,551 rows, 21 columns, 15 country codes; 7,403 positive-rated records, 2,148 excluded unrated records; 9 missing cuisine values; zero duplicate Restaurant IDs. India (code 1) accounts for 8,652 raw rows (90.59%) and 6,513 rated rows (87.97%). Rated records include 215 placeholder coordinate pairs and 18 zero costs, treated as missing. Minimum rated vote count is 4.

| Raw columns | Role |
|---|---|
| Restaurant ID, Restaurant Name, Address, Locality, Locality Verbose | Identification/context, not model inputs |
| Country Code, City | Categorical features and location lookup |
| Latitude, Longitude | Representative coordinates learned from training |
| Cuisines | Multi-label feature and derived cuisine count |
| Average Cost for two, Currency | Local cost; relative cost feature; currency label for UI |
| Has Table booking, Has Online delivery | Categorical features |
| Is delivering now, Switch to order menu | Context, not model inputs |
| Price range, Votes | Numeric features |
| Aggregate rating | Regression target |
| Rating color, Rating text | Descriptive labels, excluded from model to avoid target leakage |

Derived features: Number of Cuisines, Relative Cost, Log Votes, Log Relative Cost. Numeric missing values are imputed within fitted pipelines. Unrated rows are excluded; results do not generalize automatically to unrated restaurants.

Dataset source URL, collection date and redistribution license are not established by the supplied files. Obtain permission before publishing. Keep a local authorized copy named Dataset.csv; do not upload private or restricted data.
