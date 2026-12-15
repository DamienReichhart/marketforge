# Coins jump, rest and sit on their venue's tick

In 5.0, a coin's minutes were Student-t shocks scaled by GARCH and its regime. Against 95 fortnights of seven Binance coins (February 2024 and four other months), the typical generated fortnight was too smooth at the minute scale. Its excess kurtosis was 12 against 35. 0.09 of its variance sat in its 0.1% largest minutes, against 0.19. Its coins' kurtosis differed less than real ones (a log spread of 0.44 against 0.67). Almost no minute closed where it opened (0.3%, against 1.3-16%: XRP 16%, TRX 19%). Its minute returns reverted (lag-1 autocorrelation -0.027, against +0.011) although its prices are mids and Binance's are trades, which bounce.

**Decision.** For crypto:

- **Jumps.** About once a day (a rate of 0.001 a minute), one coin's minute jumps: its variance is multiplied by `share / rate` times an exponential draw. The jumps carry 8% of the variance, and the other minutes give that 8% up, so the catalog's volatility holds. The jump's direction is the minute's shock, and GARCH carries on from the shocks, not from the jump.
- **Activity.** 30% of a minute's variance comes in bursts, an exponential of mean 1 per coin and minute: a quiet minute barely moves, a busy one moves further. Volume follows both through its volatility term. Its persistence fell from 0.45 to 0.42, and its response to the move rose from 0.35 to 0.4.
- **One draw.** One float32 uniform per factor and minute, from a stream of its own, gives both: below the rate it is the jump's exponential, above it the burst's.
- **Venue ticks.** SOL, XRP, DOGE, TRX and LINK quote on Binance's tick (0.01, 0.0001, 0.00001, 0.00001 and 0.001), read off its February 2024 klines. These ticks are coarser than the five-significant-digit rule. BTC's 0.1 and ETH's 0.01 are already the futures ticks the spreads were fitted to.
- **Bare sides.** A quarter of a minute's sides have no wick: the bridge's draw for the high (or the low) is remapped so that a share of 0.25 lands on no excursion, and the rest keeps the bridge's distribution. On Binance, 25-51% of a coin's minutes have no upper wick, BTC 30%; the bridge gave 0.3%. To keep the range at 1.75 times what close-to-close variance implies, the remaining wicks use 0.78 of the bar's volatility, not 0.62.
- **Less jitter.** The quote jitter falls from 0.15 to 0.05 of the minute's volatility.

## Considered options

- **Activity alone.** Bursts of 50-80% raised kurtosis only to 15-20, left the top 0.1% share near 0.10, and made the coins more alike (log spread 0.25): Binance's tails are rare minutes, not a wider middle.
- **Lower degrees of freedom on the shared Student-t.** It is shared by the whole market (ADR 0005): ADR 0005 recorded blow-ups at 5 degrees, and every coin's tail would arrive together.
- **A five-significant-digit rule of four.** BTC would quote on a dollar, coarser than any venue's, and DOGE's tick would still be finer than Binance's.

## Consequences

- Every seed's candles change (model revision 3).
- Over two-week windows of BTC, ETH, DOGE, SOL, XRP and LINK in February 2024 (three seeds), every minute fact of the scorecard is within the real interquartile range. Kurtosis is 35, 0.14 of the variance sits in the 0.1% largest minutes, and the log spread of kurtosis is 0.71. 3.8% of minutes close where they opened, and lag-1 autocorrelation is -0.007. 30% have no upper wick (real median 0.30), and 9% no wick at all (0.06-0.20). Before, three facts fell outside that range.
- Minute correlations between coins are a little lower than daily ones: activity is each coin's own.
- Forex and stocks are unchanged at the minute: nothing has been measured there to tune these against.
