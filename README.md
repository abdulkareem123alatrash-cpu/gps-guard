# GPS Guard

[![Tests](https://github.com/abdulkareem123alatrash-cpu/gps-guard/actions/workflows/tests.yml/badge.svg)](https://github.com/abdulkareem123alatrash-cpu/gps-guard/actions/workflows/tests.yml)

**Detecting spoofed GPS in a taxi system.** In [TaxiFlow](https://github.com/abdulkareem123alatrash-cpu/taxiflow), the distance on a receipt comes from the driver's phone GPS, and rides go to the car that *looks* nearest. A driver with a fake-location app could add kilometres to receipts or jump the queue for rides. GPS Guard simulates realistic taxi driving in Sundsvall, adds seven kinds of GPS spoofing, and, step by step, builds and honestly evaluates detectors that catch them without raising alarms for ordinary GPS noise.

The questions are the same as in my degree project: how manipulated sensor data affects a system, and how to detect it. Here they are asked in a new domain and answered in a running system.

## Roadmap

- [x] **Step 1:** simulator: realistic drives, GPS noise, harmless disturbances, seven attacks, a labelled dataset
- [ ] Step 2: rule-based detector: physics checks and GPS vs taximeter distance
- [ ] Step 3: machine learning: features per time window, Random Forest vs Isolation Forest, split by car and day
- [ ] Step 4: live in TaxiFlow: alarms in traffic control, flagged receipts
- [ ] Step 5: results page, write-up and final README

## Step 1: the simulator

### Realistic driving

![A shift on the map, and the speed during one customer trip](docs/figures/shift.png)

**Road network** ([`gpsguard/roads.py`](gpsguard/roads.py))
- 29 real places and junctions in Sundsvall and around it: the city centre, the hospital, Birsta, the university, E4 over Sundsvallsbron, Alnöbron, Timrå, Midlanda airport and Härnösand.
- 36 roads between them, each with a road class and speed limit (40–110 km/h) and gentle curves.
- The coordinates are approximate and hand-drawn, not OpenStreetMap. What matters for spoofing detection is realistic *driving*, not the exact shape of each street.

**Driving** ([`gpsguard/trips.py`](gpsguard/trips.py))
- The fastest route by Dijkstra.
- Speed planned like a real driver: each driver's own habit (±6 % around the limit), slower in curves (sideways acceleration under 2 m/s²), and red lights at 35 % of junctions (5–45 s).
- Smooth acceleration, at most 1.8 m/s² speeding up and 2.5 m/s² braking. Position follows exact constant-acceleration kinematics, so tests can check these limits.
- **A whole shift:** drive to a customer, wait, drive the trip, wait at a taxi rank or where you are, repeat. Every second is labelled with its phase (idle, approach, pickup, customer, dropoff, to rank).

### What the phone and the taximeter report

![A standing car's GPS jitter, a multipath burst in the centre, and an outage in a parking garage](docs/figures/noise.png)

**The phone** ([`gpsguard/gps.py`](gpsguard/gps.py)) sends:
- a report every 1, 2 or 4 seconds, depending on the phone, with a little timing jitter, and about 3 % of reports lost
- noise: a slowly wandering error (Gauss–Markov, σ = 3 m, about one minute) plus small jitter, so a standing car "moves" a few metres
- a reported speed and accuracy estimate

**Harmless disturbances** a detector must *not* raise an alarm for:
- **Multipath** near tall buildings in the centre: 15–60 m off for 5–25 s. The phone usually, not always, reports worse accuracy then.
- **Outages** in parking garages (30–180 s without reports, then a few rough fixes) and briefly under bridges.

**The taximeter** is the car's own distance counter, independent of the phone: the true distance with a ±1 % calibration error, in 10 m steps. A second, unspoofed sensor is what makes cross-checking possible, as in the sensor consistency defence of my degree project.

### Seven attacks

![The seven attacks, each zoomed in: truth in grey, reports in blue, the attacked stretch in orange](docs/figures/attacks.png)

| Attack | What the driver gains | Strength in the dataset |
|---|---|---|
| **Jump:** teleport for 10–90 s | Looks nearest and gets a ride | 500–5000 m |
| **Offset:** the track moved for 2–10 min | Looks nearer than it is | 30–400 m |
| **Drift:** the position slides away slowly | Same, harder to notice | 0.3–3 m/s |
| **Replay:** an old recording played back | Hides where the car is | starts at the nearest point of the recording |
| **Freeze:** the position stops changing | Hides movement | 60–600 s |
| **Inflate:** zigzag sideways on a customer trip | Longer GPS distance on the receipt | 10–60 m of zigzag |
| **Time shift:** the true track, but late | Hides where the car is now | 10–120 s |

- **Two kinds of spoofing tool.** Half the attacks use a *naive* tool that reports speed 0 and the same accuracy every time, as many mock-location apps do. The other half use a *careful* tool with believable speed and accuracy. A detector must not rely on the naive tool's fingerprint alone.
- **The taximeter is never spoofed,** since it is the car's own hardware.

### The dataset

`python scripts/generate_dataset.py` builds 12 cars × 10 days × 4-hour shifts in about 15 seconds:

| Label | Reports | Share | Attacks | Median length |
|---|---:|---:|---:|---:|
| normal | 889,111 | 96.3 % | | |
| jump | 1,064 | 0.12 % | 38 | 50 s |
| offset | 6,159 | 0.67 % | 45 | 300 s |
| drift | 5,314 | 0.58 % | 40 | 250 s |
| replay | 4,993 | 0.54 % | 40 | 248 s |
| freeze | 3,870 | 0.42 % | 33 | 180 s |
| inflate | 6,893 | 0.75 % | 30 | 332 s |
| time_shift | 5,809 | 0.63 % | 42 | 296 s |

That makes 923,213 reports and 268 attacks. The normal reports include 13,594 multipath reports and 2,959 outage reports. Attacks are rare, as in reality, so accuracy alone will be a useless measure: 96 % is reached by never raising an alarm.

**Columns:**
- `car_id`, `day`, `t`
- what the phone says: `lat`, `lon`, `speed_kmh`, `accuracy_m`
- the taximeter: `odometer_m`
- what the car was doing: `phase`, `trip_id`
- the harmless disturbance: `benign`
- the answer: `label`, `attack_id`, `attack_strength`, `naive_tool`
- the truth, for evaluation only and never as input to a detector: `true_lat`, `true_lon`

## Try it

```cmd
pip install -r requirements-dev.txt
python scripts/generate_dataset.py
python scripts/make_figures.py
pytest -q
```

The same `--seed` always gives exactly the same data. `--cars`, `--days`, `--hours` and `--attack-share` change its size.

## Project structure

```
gpsguard/
├── geo.py        flat map around Sundsvall, distances, headings
├── roads.py      road network, fastest route, dense road shapes
├── trips.py      speed planning, second-by-second driving, a whole shift
├── gps.py        phone reports, noise, multipath, outages, taximeter
├── attacks.py    the seven attacks and how they are planned
├── dataset.py    many cars and days, summary, save and load
└── plots.py      the figures in docs/figures/
scripts/          generate_dataset.py, make_figures.py
tests/            pytest: driving physics, noise, every attack, reproducibility
```

## Design decisions

- **The truth is always known.** Noise and attacks are added on top of the true movement, so every report can be scored. The truth columns exist for evaluation only.
- **Harmless disturbances are part of the data.** A detector that flags every multipath burst or garage exit is useless to traffic control.
- **Attack strength in natural units.** Step 3 can then answer "how weak an attack can we still catch?", not just give one average score.
- **Reproducible:** each car-day has its own seed derived from one master seed, with no hidden randomness.
- **Split by car and day later.** Neighbouring reports from the same drive are almost identical. Random splitting would leak, as I showed in my degree project (97 % vs 45 %).

## Limitations

- The roads are a hand-drawn approximation, and the noise model is simpler than real GPS: no satellite geometry, and no difference between phone models beyond the report interval.
- The attacks are my own models of what spoofing tools do. A detector tuned only on them may overfit the simulator. This is why the strengths are drawn from wide ranges, the careful tool hides the obvious fingerprint, and later steps will test on attack strengths and variants the model has not seen.
