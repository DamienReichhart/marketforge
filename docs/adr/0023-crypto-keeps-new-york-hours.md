# Crypto keeps New York's hours

In 5.0, crypto's day was a cosine in UTC peaking at 15:00, plus funding bursts and a weekend factor. Against the weekday hours of seven Binance coins over five months of 2021-2024, it ran ahead of the market. It rose through the European morning: 11:00 UTC was 1.39 times the average variance, against 0.68. It was too quiet as the UTC day turned (0.63 against 1.18), and it peaked before the US open, which moves an hour with daylight saving time.

**Decision.** Crypto's volatility is flat through Asia and Europe. On weekdays, it then follows the US day on New York time:

- a session from 08:30 to 18:30 (0.22);
- a burst at the 08:30 data releases (1.1, fading over 15 minutes);
- a burst at the 09:30 open (0.73, fading over 140 minutes).

A burst as the UTC day turns (0.44, fading over 70 minutes) and the funding bursts are added every day. Weekends are scaled by 0.82. The constants were fitted to the real weekday hourly profile and weekend share. As before, the factor is normalised over the reference year, so the volatility holds.

## Considered options

- **The cosine with another peak and width.** It cannot be flat for eight hours, then rise within two.
- **A UTC-only shape.** The US open moves between 13:30 and 14:30 UTC with New York's daylight saving time, and the real profile moves with it.

## Consequences

- Every seed's candles change (model revision 3).
- Over the same five months (two seeds, four coins), the simulated weekday profile is within about 0.2 of the real one at every hour. Its weekends carry about 0.4 of a weekday's variance (real: 0.42).
- Volume follows the same shape, through its seasonality term.
- US holidays are not modelled: Thanksgiving trades as a weekday.
