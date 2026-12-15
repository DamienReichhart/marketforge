# Volatility remembers days, and falls raise it

Minute GARCH dies within a day, and the regimes changed every few days: nothing in the model remembered last week's turbulence. Against real daily data (US indices since 1990, the Fed's noon rates of six majors since 1990, Binance BTC and ETH since 2017, four-year windows), an equal-weight basket of 20 stocks had a |r| autocorrelation of 0.08 at five days and 0.035 at twenty (real: 0.18-0.36 and 0.08-0.19), and almost no leverage (-0.03 over five days, real -0.12 to -0.10): a fall did not make the next days turbulent, as 2008 and 2020 did. Forex had the opposite fault: its regime volatility levels, 0.5 to 1.8 every few days, gave it daily tails twice as heavy as the majors' (excess kurtosis 6.4 against 1.5-3.7) and a volatility of monthly volatility above theirs.

**Decision.** Each market has a daily log volatility x, a daily EGARCH(1,1) shared by its whole market:

    x' = phi x + response (|S| - E|S|) - leverage S + noise eta

where S is the market's day along its global direction (ADR 0016) in units of its standard deviation, and eta a normal from the market's own stream. Every series' volatility is multiplied by `exp(x - offset)`, minutes and gaps alike.

- **S is centred and of unit variance by construction**: the direction and stress shocks of each minute weighted by its volatility, without the regime's trend or the Student-t scale. A persistence of 0.98-0.99 amplifies any bias in the drive about a hundred times in the level: the first version, with the trend and the stress variance inside S, made daily volatility 7-9% higher than the catalog's.
- **The offset is exact.** x is a sum of independent drives, so `E[exp(2x)]` is the product of their moment generating functions, which have a closed form for normal S. The catalog's volatility holds (ADR 0018), without the percent-level noise a simulation of the recursion carried.
- **Per market:** stocks are driven by falls alone (leverage 0.08, half-life 60 days); crypto by both (response 0.03, leverage 0.025, half-life 30 days); forex by neither, only by its own persistent noise (half-life 90 days). The per-factor slow volatility, which no longer has to carry a market's calm and turbulent years, is 0.15 instead of 0.25.
- The checkpoint carries x and the last day's S.

## Considered options

- **A slower GARCH at the minute.** Persistence near 1 at the minute makes every minute's shock matter for months and puts the leverage at the wrong horizon (minutes, not days).
- **A symmetric response for stocks.** It made the day after any big move too turbulent (|r| autocorrelation 0.3 at a day) for what it added to the five- and twenty-day memory.
- **Calibrating the offset by simulation.** Fast enough cached, but it carries Monte Carlo noise into every market's volatility, which ADR 0018 rejected for the regimes.

## Consequences

- Every seed's candles change (model revision 3).
- Median over four-year windows of 2012-2024 (three seeds): every forex daily fact falls within the real interquartile range (excess kurtosis 2.1, |r| autocorrelation 0.12, 0.11 and 0.07 at one, five and twenty days, vol of vol 0.34); the stock basket's |r| autocorrelation is 0.26, 0.18 and 0.11 and its leverage about -0.09 (real -0.12 to -0.10), with a vol of vol of 0.45; crypto's leverage is -0.04, as BTC's and ETH's, and its vol of vol 0.39 (BTC and ETH: 0.39-0.48).
- Daily volatility is the catalog's (34 years, six seeds: BTCUSD 0.566 against 0.572 before, AAPL 0.254 against 0.251).
- A four-month sample's realised volatility now varies as a real market's does: a coin's is 0.7 to 1.4 times its catalog volatility, so short samples estimate it less precisely.
- Regime labels separate volatility less within a month: a calm month's crash can be quieter than a turbulent month's high-volatility spell. Over years, crashes are still the most volatile regime.
