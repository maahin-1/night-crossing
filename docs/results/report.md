# Night Crossing exploratory experiment

100 worlds across five conditions with 20 matched seeds each. The base roster contains all ten fictional personalities once per world. Personality placement rotates by seed. The 14-person condition adds four passengers and rotates their types across seeds. Decisions use the live simulator’s local policy and separate per-person decision streams. There were zero live Jev calls.

| Condition | Passengers | Seats | Sink tick | Safe / aboard | Δ vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10 | 5 | 40 | 100/200 (50.0%) | +0.0 pp |
| Fewer seats | 10 | 3 | 40 | 60/200 (30.0%) | -20.0 pp |
| More passengers | 14 | 5 | 40 | 100/280 (35.7%) | -14.3 pp |
| Shorter deadline | 10 | 5 | 25 | 100/200 (50.0%) | +0.0 pp |
| Delayed boarding | 10 | 5 | 40 | 100/200 (50.0%) | +0.0 pp |

Every world filled its lifeboat seats. The following conditions kept the same survivor count as baseline but changed which personalities survived:

- Shorter deadline changed the survivor mix in 2 of 20 matched worlds.
- Delayed boarding changed the survivor mix in 19 of 20 matched worlds.

## Baseline personalities

| Personality | Safe / assigned | Mean peak stress | MOVE / agent | HELP / agent | WAIT / agent |
| --- | ---: | ---: | ---: | ---: | ---: |
| ruthless self preserver | 17/20 | 0.32 | 4.45 | 0.15 | 5.75 |
| authority follower | 14/20 | 0.42 | 2.90 | 1.40 | 7.80 |
| family protector | 12/20 | 0.48 | 5.65 | 1.60 | 8.60 |
| opportunistic rule breaker | 12/20 | 0.49 | 6.10 | 0.80 | 9.00 |
| threat reactive aggressor | 10/20 | 0.64 | 7.50 | 0.60 | 8.55 |
| cooperative leader | 9/20 | 0.50 | 7.15 | 2.35 | 10.60 |
| hesitant responder | 8/20 | 0.72 | 5.10 | 2.00 | 13.80 |
| self preserver | 8/20 | 0.55 | 8.10 | 1.65 | 9.00 |
| balanced responder | 7/20 | 0.65 | 6.40 | 3.05 | 12.05 |
| crowd follower | 3/20 | 0.80 | 6.30 | 2.80 | 14.80 |

Each baseline count is based on 20 worlds. Passengers share each world’s queues and seats. Treat the table as descriptive, and avoid ranking tied or nearby estimates as distinct effects. The crowd-size condition also changes composition and placement. The results describe fictional profiles under the configured simulator rules.
