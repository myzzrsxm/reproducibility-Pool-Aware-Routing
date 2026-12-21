# Dataset Source and Redistribution Note

## Source

The manuscript uses the Crowdflower (2015) **Twitter US Airline Sentiment**
dataset. The bibliography cites the original dataset and uses its Kaggle
dataset page as a locator:

`https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment`

The local frozen file is:

`reproducibility/data/Tweets.csv`

## Local file identity

| Property | Value |
|---|---|
| Rows | 14,640 |
| Columns | 15 |
| SHA-256 | `EA94B23F41892B290DEC3330BB8CF9CB6B8BC669EAAE5F3A84C40F7B0DE8F15E` |
| Sentiment counts in manuscript | 9,178 negative; 3,099 neutral; 2,363 positive |

The exact columns are:

```text
tweet_id
airline_sentiment
airline_sentiment_confidence
negativereason
negativereason_confidence
airline
airline_sentiment_gold
name
negativereason_gold
retweet_count
text
tweet_coord
tweet_created
tweet_location
user_timezone
```

## Fields used by the experiment

The query uses the sentiment label, the operational negative-reason field, the
airline, retweet count, numeric tweet identifier, and text for fitting the
naive-Bayes proxies. The exact suffix joins the airline score to a deterministic
low-cost/network class and selects the six highest-retweet records per
airline, using the numeric tweet identifier as a final tie-breaker.

## License and redistribution

The original source is credited as Crowdflower (2015). The license and
redistribution terms of the local mirror were not independently established
from the supplied materials.

Therefore:

- the local package may be used for internal reproduction;
- public artifact release remains blocked until the dataset terms are
  verified;
- if redistribution of tweet text or user-related fields is not permitted,
  remove the raw file from the public artifact and provide a lawful download
  procedure plus the printed SHA-256 check;
- the public artifact must not imply that the authors own the dataset or that
  the Kaggle mirror is the original publication venue.

## Baseline integrity

The tests and manuscript do not alter the source labels to improve reported
performance. Reference labels are fixed by the dataset. Audit sampling is
random over the actual unresolved pool; exploitation ordering is separately
recorded and is never passed off as a random audit sample.
