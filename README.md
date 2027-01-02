# GPS Guard

[![Tests](https://github.com/abdulkareem123alatrash-cpu/gps-guard/actions/workflows/tests.yml/badge.svg)](https://github.com/abdulkareem123alatrash-cpu/gps-guard/actions/workflows/tests.yml)

**Detecting spoofed GPS in a taxi system.** In [TaxiFlow](https://github.com/abdulkareem123alatrash-cpu/taxiflow), the distance on a receipt comes from the driver's phone GPS, and rides go to the car that *looks* nearest. A driver with a fake-location app could add kilometres to receipts or jump the queue for rides. GPS Guard simulates realistic taxi driving in Sundsvall, adds seven kinds of GPS spoofing, and, step by step, builds and honestly evaluates detectors that catch them without raising alarms for ordinary GPS noise.

**[See the results page](https://abdulkareem123alatrash-cpu.github.io/gps-guard/)** for the findings at a glance, or read the **[report](docs/report.md)** for the whole project: method, results, mistakes and limits.

The questions are the same as in my degree project: how manipulated sensor data affects a system, and how to detect it. Here they are asked in a new domain and answered in a running system.

## Roadmap

- [x] **Step 1:** simulator: realistic drives, GPS noise, harmless disturbances, seven attacks, a labelled dataset
- [x] **Step 2:** rule-based detector: physics checks and GPS vs taximeter, evaluated on unseen cars
- [x] **Step 3:** machine learning: 68 features, Random Forest vs Isolation Forest vs rules, at the same false-alarm budget
- [x] **Step 4:** live in TaxiFlow: an installable package, alarms in traffic control, receipts from the taximeter
- [x] **Step 5:** [results page](https://abdulkareem123alatrash-cpu.github.io/gps-guard/), [report](docs/report.md) and this README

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

- **Two kinds of spoofing tool.** Half the attacks use a *naive* tool that reports speed 0 and the same accuracy every time, as many mock-location apps do. The other half use a *careful* tool with believable accuracy and a smooth speed taken from its fake track, like an app playing back a planned route. It also eases an offset, replay or time shift in and out over 20–60 s instead of jumping. A detector must not rely on the naive tool's fingerprint or on a sudden hop.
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

## Step 2: a rule-based detector

[`gpsguard/rules.py`](gpsguard/rules.py) checks every report against physics and against the taximeter, the one sensor a driver can't spoof. Every rule looks only at the past, so the same code can run live in TaxiFlow, and every alarm comes with a reason a traffic controller understands, for example *"GPS hoppade 1480 m som bilen inte körde"*.

| Rule | The question it asks | Meant for |
|---|---|---|
| **hop** | Did the GPS jump further than the taximeter counted in the same seconds? | jump, offset, replay |
| **frozen** | Has the position stayed *exactly* the same for 8 reports? | naive freeze |
| **tool** | The same accuracy 12 times in a row, or "standing still" while the taximeter runs? | naive tools |
| **farther** | Has the GPS moved further in a straight line than the car drove in 2 minutes? | drift, replay |
| **longer** | Is the GPS path more than 25 % (+120 m) longer than the distance driven? | inflate |
| **still** | Is the taximeter running while the GPS hardly moves? | freeze, replay |
| **lag** | Does the GPS speed follow the taximeter's speed, but late? This is checked by cross-correlating the two speed profiles. | time shift |
| **mismatch** | Do the two speed profiles not match at any lag? | replay |

- **Margins use the phone's own accuracy estimate,** so multipath bursts that the phone knows about don't trigger alarms.
- **Path length uses a dead band,** so a standing car's jitter doesn't count as driving.

### Results on cars the thresholds never saw

The thresholds were set from physics and checked on cars 1–6. All numbers below are from **cars 7–12**: 259 hours of driving with 134 attacks.

| | Rules |
|---|---:|
| Attacks caught | **94.0 %** |
| Median time to first alarm | 12 s |
| False alarms per hour | **0.015** (4 in 259 h: 3 garage exits, 1 multipath) |
| False alarms per hour, same cars with no attacks at all | 0.015 |
| Report-level precision / recall | 0.70 / 0.71 |

0.015 false alarms per hour is about one per car every two weeks of full-time driving. Precision and recall per report are lower than the attack-level numbers, because most rules need a few reports before they fire, and the end of a slow attack looks normal.

![Share of attacks caught per kind, naive vs careful tool](docs/figures/rules_detection.png)

**How weak an attack can the rules catch?** In a controlled experiment, each attack was inserted 40 times per strength and tool at random places in the test cars' clean drives:

![Detection rate against attack strength for six attacks, naive vs careful tool](docs/figures/rules_strength.png)

**What the rules do well:**
- **The naive tool is always caught,** by its fingerprint. That is the easy part.
- **Careful attacks are caught when they are strong enough:**
  - teleports of 100 m or more: 95–100 %
  - freezes of 30 s or more: 98–100 %
  - time shifts of 20 s or more: 100 %
  - drift from 0.6 m/s: 92 % or more
  - replays: 100 %

**What they miss, with the careful tool:**
- **Small offsets:** under 50 m, almost never caught (2–12 %), and 75–85 % from 100 m. A parallel track that moves exactly like the car, just beside it, breaks no physics. Only a map can tell that it is off the road.
- **Gentle zigzag:** under 20 m, rarely caught (at most 18 %), and 38–60 % at 40–60 m. The dead band that keeps standing cars quiet also hides small zigzags.
- **Slow drift sideways while driving straight:** the straight-line distance hardly changes, so under 0.3 m/s it is not seen. There is a test that documents this blind spot.
- **Time shifts under 10 s** (5 % at 5 s, 50 % at 10 s), which is within the speed profiles' own noise.

These are the targets for step 3: can machine learning, with many small signals combined, see what single rules can't?

**A bug found on the way:** the first version smoothed positions over the last three reports. Across a 24-second gap at 95 km/h that mixed points 600 m apart and looked like a jump, which gave 1.2 false alarms per hour. The rules now use raw positions with accuracy margins, and a regression test drives through a gap.

## Step 3: machine learning

Can a model, weighing many weak signals together, catch what single rules miss?

**Features** ([`gpsguard/features.py`](gpsguard/features.py)): 68 per report, all from the past only. A test moves the future and checks that no earlier feature changes.
- **GPS vs taximeter** over 30 s, 60 s and 4 min: straight-line and path distance against the distance driven
- **Speed:** the phone's reported speed against the taximeter's speed and the speed from the positions
- **Shape:** the spread sideways from the direction of travel, and how often the track turns left-right-left
- **The phone:** accuracy level and spread, reports per minute, gaps
- **The rules' own measurements** from step 2
- **Deliberately left out:** what the car was doing (phase) and where it was. In the simulation attacks only happen in some phases, so a model could learn "attacks happen on customer trips", a shortcut that would not hold in reality.

**Models** ([`gpsguard/ml.py`](gpsguard/ml.py)):
- **Random Forest:** supervised, learns from labelled attacks.
- **Isolation Forest:** unsupervised. It is trained only on normal driving, never sees an attack, and flags anything unusual.
- **Rules + Random Forest:** an alarm if either raises one.

**A fair setup:**
- **Three groups of cars, never mixed:** cars 1–4 train the models, cars 5–6 choose each detector's alarm threshold, cars 7–12 test.
- **The same false-alarm budget for everyone:** each threshold is the lowest that keeps false alarms on cars 5–6 at or under 0.03 per hour and under 0.5 % of normal time. No detector can look better by raising more alarms.
- **Smoothed scores:** a model's score is averaged over the last three reports, so one odd report doesn't raise an alarm.

### Results on the test cars

| Detector | Attacks caught | False alarms per hour | Median delay |
|---|---:|---:|---:|
| Rules (step 2) | 94.0 % | 0.015 | 12 s |
| Random Forest | 99.3 % | 0.015 | 10 s |
| Isolation Forest | 47.8 % | 0.035 | 82 s |
| **Rules + Random Forest** | **99.3 %** | 0.031 | 8 s |

![Detection rate against attack strength, careful tool: rules, Random Forest, Isolation Forest and both combined](docs/figures/ml_strength.png)

**What machine learning adds** (careful tool, from the strength experiment):

| Attack | Rules | Rules + Random Forest |
|---|---:|---:|
| Offset 50 m | 12 % | **72 %** |
| Offset 100 m | 75 % | **100 %** |
| Zigzag 20 m | 18 % | **75 %** |
| Time shift 5 s | 5 % | **100 %** |
| Drift 0.3 m/s | 55 % | **70 %** |

- **The model found a rule I hadn't written.** Its most important signal is the gap between the phone's *reported* speed and the taximeter's speed. A time shift of only 5 s makes the phone report the speed of 5 s ago. When a car pulls away from a red light, that differs from the taximeter by up to 9 m/s. The rules never compared these two. That is a lesson in itself: the model pointed to a missing check, which is easy to add as a rule.
- **The rules are better at teleports:** 95 % at 100 m against the forest's 52 %. The hop rule reacts to a single report, while the smoothed model needs more. This is why the combination is best: each covers the other's gaps.
- **Isolation Forest is weak here.** Without labels it only flags the grossest attacks, such as a 1000 m jump or a 4-minute freeze. It would still be useful against an attack nobody has thought of, but it is not the main detector.
- **Still out of reach:** offsets of 20 m (25 %), drift of 0.1 m/s and zigzags of 5 m. These are within GPS noise, and no combination of these signals can separate them. Catching them needs information the system doesn't have, such as a street map or a second GPS.

![The features that matter most for the Random Forest](docs/figures/ml_importance.png)

### Leakage, as in my degree project

The same Random Forest, judged two ways:

| Split | Average precision |
|---|---:|
| Random reports for training and test (neighbouring reports on both sides) | 0.998 |
| By car: train on cars 1–6, test on cars 7–12 | 0.969 |

The gap is smaller than in my degree project (97 % vs 45 %), because here every car drives the same kind of trips. It still points the same way: a random split flatters the model. All numbers in this README are by car.

### Mistakes found on the way, and fixed

- **An unrealistic careful tool.** It first took its speed straight from noisy positions, so the speed jumped 4 km/h between reports against a real phone's 1.5. The first model learnt to spot *my simulator*, not spoofing. The tool now reports a smooth speed, and all the numbers were rerun.
- **A look into the future.** The speed comparison smoothed over a centred window and used the next second's position, a few seconds of the future that a live system doesn't have. Both now look only backwards, and a test guards it.
- **A loophole in the scoring.** An alarm that never stopped could merge into one long episode that touched an attack and so count as "no false alarm". False alarms are now counted only outside attack windows, and the calibration also limits the share of normal time under alarm.

## Step 4: live in TaxiFlow

GPS Guard is now a Python package (`pip install` straight from GitHub) with a small live interface, `gpsguard.live.LiveDetector`. [TaxiFlow](https://github.com/abdulkareem123alatrash-cpu/taxiflow) uses it in its background round.

```python
from gpsguard.live import LiveDetector

detector = LiveDetector("models/detectors.pkl")   # or LiveDetector() for the rules only
verdict = detector.check(reports)   # the car's last ten minutes: t, lat, lon, speed_kmh, accuracy_m, odometer_m
if verdict and verdict.alarm:
    print(verdict.reason, verdict.source)         # "GPS hoppade 1980 m som bilen inte körde", "regler"
```

- **The same detectors as in steps 2 and 3**, at the thresholds chosen there: the rules always, and the Random Forest when a trained model is given (the combined detector: rules or forest).
- **Only the last few seconds count.** The detectors look at ten minutes of history, but an alarm is raised only if something fired in the last 8 seconds, so an old jump doesn't keep the alarm on.
- **A reason a person can act on**, in Swedish, taken from the most telling rule that fired.
- **No verdict without enough data:** fewer than 10 reports, under two minutes of history, or no taximeter reading.
- **Fast enough:** one check of ten minutes of reports takes about 10 ms with the rules and 30 ms with the model.

In TaxiFlow, a 15-minute live run with 8 simulated cars, 2 of them cheating, gave alarms for both cheating cars and none for the six honest ones. All 3 of the cheaters’ customer trips were marked, and none of the 13 honest trips. Rides now take their distance from the taximeter, not the phone.

## Try it

```cmd
pip install -r requirements-dev.txt
python scripts/generate_dataset.py
python scripts/make_figures.py
python scripts/evaluate_rules.py
python scripts/train_ml.py
python scripts/make_page.py
pytest -q
```

The same `--seed` gives the same data on the same computer. Across computers (Windows/Linux, other NumPy versions) the last decimals can differ, so the counts differ slightly, but the conclusions stay the same. `train_ml.py` takes about five minutes. It saves the models in `models/`, which is not in git, and the results in `results/`. `--cars`, `--days`, `--hours` and `--attack-share` change its size.

## Project structure

```
gpsguard/
├── geo.py        flat map around Sundsvall, distances, headings
├── roads.py      road network, fastest route, dense road shapes
├── trips.py      speed planning, second-by-second driving, a whole shift
├── gps.py        phone reports, noise, multipath, outages, taximeter
├── attacks.py    the seven attacks and how they are planned
├── dataset.py    many cars and days, summary, save and load
├── rules.py      the rule-based detector
├── features.py   68 features per report, from the past only
├── ml.py         Random Forest, Isolation Forest, fair calibration, leakage check
├── evaluate.py   honest scoring, the strength experiment
├── live.py       LiveDetector: checks one car's recent reports in a running system
└── plots.py      the figures in docs/figures/
scripts/          generate_dataset.py, make_figures.py, evaluate_rules.py, train_ml.py, make_page.py
docs/             index.html (the results page), report.md, figures/
results/          rules.json, rules_sweep.csv, ml.json, ml_sweep.csv
tests/            pytest: driving physics, noise, attacks, rules, features (no peeking ahead), scoring, live checks, the results page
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
