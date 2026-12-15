# Index CFDs are the stock market

ADR 0016 had SPXUSD follow the stock market's regime but not its shocks: it shared only the global shock, through the forex market's risk direction, and moved on the forex calendar's seasonality round the clock. At each NYSE close it correlated 0.49-0.53 with an equal-weight basket of 20 large caps, and its own daily facts were the forex market's, not a stock index's: |r| autocorrelation 0.10 at a day and five, no leverage (-0.01).

**Decision.** An index CFD is the stock market, by its share of it (ADR 0016's risk loading relative to the S&P 500's: 1 for SPXUSD and NSXUSD, 0.8 for the European indices, 0.6-0.7 for the others).

- **Shared common move.** The stock market's common move net of the world's, and its part of the stress shock, are drawn from streams keyed by the seed and the day, as the global shock is: the stock simulator's global direction is `c w + sqrt(1 - c^2) m` with m from that stream instead of its own shocks' (the correlation matrix is kept exactly), and its gaps add up the same minutes. The forex market computes the same values on its own, so markets still run apart (ADR 0001) and nothing depends on what else is generated (ADR 0007).
- **Round the clock.** An index CFD's shock is `0.97 share` times that common move plus its own part, every minute. Its own part is its correlated shock before the world's tie, so the fitted matrix still ties it to the other indices and to currencies, and its variance stays 1: out of NYSE hours, what it does is what the stocks' next open adds up. Its gap after a closure is the stocks' over the same minutes. Its stress is the stock market's only.
- **Its own day shape.** In NYSE hours it has the stocks' intraday shape and 70% of a weekday's variance (the S&P 500's share; the rest overnight), at the same daily total.
- **Its daily volatility is the stock market's** (ADR 0020), replayed exactly by the forex simulator from the shared streams, the stock regime chain it already runs and the stock market's own day draw; the forex checkpoint carries it.

## Considered options

- **Only during NYSE hours.** Its overnight moves then had nothing to do with the stocks' next gap: correlation 0.65-0.71 at the close.
- **Simulating the stock market's factors in the forex simulator.** Exact, but the forex simulator would draw and correlate every stock's shocks each day to use one number a minute: the common move is that number.

## Consequences

- Every seed's candles change (model revision 3).
- At each NYSE close, SPXUSD correlates about 0.83 with an equal-weight basket of 20 large caps (2012-2024, three seeds), with a beta of 0.55: the basket is mostly tech, about 1.4 times as volatile, and a whole-market basket correlates 0.93 with it, which bounds what any index can reach. Its daily facts are those of US indices (|r| autocorrelation 0.26, 0.22 and 0.12 at one, five and twenty days; vol of vol 0.42), with leverage about -0.08.
- Indices are tied to each other through the stocks: SPXUSD and NSXUSD correlate about 0.83 minute to minute, in NYSE hours and out of them.
- The forex simulator draws two more streams of 1440 numbers a day when an index CFD is generated.
