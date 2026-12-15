# Regime labels are honest and crashes are rare

ADR 0018 weakened the trends to keep the volatility budget: a spell of `trend_down` or a crash fell a quarter of its own standard deviation on average. Measured on H1 candles over 2012-2024 (three seeds), that was too weak for the labels to mean what they say: 44-48% of BTCUSD's and AAPL's `trend_down` spells rose, and so did 39-50% of their crashes. Crashes were also far too frequent and far too shallow: 41 crash spells a year on BTCUSD and 12 on AAPL, falling on average 2.2 and 1.2 hourly standard deviations, about 6% of the time. A real market crashes a few times a decade, and a crash is the deepest fall a market makes.

**Decision.** Labels are held to their names, and crashes to their rarity, within the volatility budget.

- **Trends.** A spell of `trend_down` falls 0.55 of its own standard deviation on average and a crash 0.9; `range` and `high_volatility` are flat; `trend_up`'s strength is solved per market so that centring (the long-run drift is the catalog's, ADR 0013) moves no regime at all. Each strength is then exactly what the label states.
- **Crashes are reached rarely.** The transition matrices make a crash about one to two spells a year (1.3-1.6% of the time in crypto and stocks, 0.7% in forex), lasting two to four days; about half of the crashes in crypto and stocks, and a third in forex, end in a rebound (`trend_up`).
- **Regime volatility levels are close together** in forex and stocks (0.85 to 1.25 outside crashes, against 0.5 to 1.8): a market's calm and turbulent months come from its daily volatility (ADR 0020), which lasts, not from regimes that change every few days.

## Considered options

- **Stronger trends everywhere.** Every extra tenth of a standard deviation adds variance at a year: at (1.0, -1.4, 0, -0.3, -1.5) a coin moved 1.6 a year (ADR 0018). The strengths here add 0.18-0.21 of a spell's variance, against 0.05-0.10 before, and a year's variance stays 0.9-1.4 times 252 days' (real: 0.9-1.0 for the Fed's majors, 1.3 for US indices).

## Consequences

- Every seed's candles and labels change (model revision 3).
- Over 2012-2024 (three seeds, H1): crashes fall in 75-88% of their spells, 1-2 a year, 1.6% of the time in crypto and stocks; a BTCUSD crash averages about -20 hourly standard deviations, AAPL's -7, EURUSD's -8. `trend_down` falls in 60-66% of its spells (EURUSD the least), `trend_up` rises in 64-69%.
- A detector finds trends a little more easily than before, though most of a regime's signal is still its volatility; crashes are now a rare, deep event worth detecting.
