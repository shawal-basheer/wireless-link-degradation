# Wireless Link Degradation

Predicting wireless link degradation in industrial IoT networks with lightweight machine learning.

The question: does machine learning give a better early warning than simply watching the packet delivery ratio (PDR)?

New here, or an AI agent? Start with [AGENTS.md](AGENTS.md): goal, status, rules and common misunderstandings.

## Data

The project uses the IEEE 802.15.4g SUN dataset, measured in an industrial warehouse from 31 July to 10 November 2019: 11 nodes, each using 3 modulations (FSK, OQPSK, OFDM), which gives 33 links.

- Data: https://github.com/wine-uoc/wisun_traces
- Paper: Tuset-Peiró, P.; Gomes, R.D.; Thubert, P.; Cuerva, E.; Egusquiza, E.; Vilajosana, X. A Dataset to Evaluate IEEE 802.15.4g SUN for Dependable Low-Power Wireless Communications in Industrial Scenarios. Data 2020, 5, 64. https://doi.org/10.3390/data5030064

The data belongs to its authors and is not copied here. `download_data.py` gets it from their repository.

## The prediction task

- Packets are grouped into windows of 10 packet numbers, about 10 minutes, with 30 packets sent per link.
- Each row starts with a healthy link: at least 24 of 30 packets received.
- The label is 1 if any of the next 6 windows (about 1 hour) has fewer than 21 of 30 received.
- The split is by date: training until 10 October, validation from 11 October, test from 27 October, with a 3 hour gap before validation and before test.

## How to run

Python 3.12 was used.

```
pip install -r requirements.txt
python download_data.py
python clean_dataset.py
python check_data.py
python baselines.py
python train_models.py
python check_models.py
```

Adding `--test` to `baselines.py` and `train_models.py` scores the test data. This is meant to be done once, at the very end.

## Results so far, on validation

All methods are compared at the same false alarm rate (4.2%). Model settings and warning limits were chosen on this same validation data. The test data has not been scored yet.

| Method | Precision | Recall | Episodes missed, of 763 |
|---|---|---|---|
| Current PDR baseline | 44.0% | 43.0% | 157 |
| Logistic Regression, PDR only | 46.5% | 47.5% | 181 |
| Random Forest, PDR only | 46.6% | 47.7% | 178 |
| Gradient boosting, PDR only | 46.9% | 48.2% | 170 |
| Logistic Regression, all features | 47.3% | 49.1% | 174 |
| Random Forest, all features | 47.7% | 49.9% | 166 |
| Gradient boosting, all features | 47.9% | 50.4% | 148 |

The models find more degrading windows than the baseline, but only gradient boosting with all features misses fewer whole episodes.

## Files

- [AGENTS.md](AGENTS.md): guide for people and AI agents
- [docs/METHOD.md](docs/METHOD.md): data problems, every column, label, split and decisions
- [docs/RESULTS.md](docs/RESULTS.md): full results and their limits
- `download_data.py`: downloads the original data
- `clean_dataset.py`: cleans the data and builds the features and labels
- `check_data.py`: checks the cleaned data, labels and timing
- `baselines.py`: the two simple rules and the scoring functions
- `train_models.py`: trains, tunes and scores the models
- `check_models.py`: checks how sure the results are
- `models/`: the trained models
- `results/`: the validation scores

Files ending in `.joblib` can run code when they are opened. Only open them if you trust where they came from.
