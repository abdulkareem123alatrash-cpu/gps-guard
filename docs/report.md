# GPS Guard: detecting spoofed GPS in a taxi system

*Abdulkareem Alatrash · January 2027 · [code](https://github.com/abdulkareem123alatrash-cpu/gps-guard) · [results page](index.html)*

## Summary

Rules and a Random Forest together catch 99.3 % of spoofing attacks on cars they never saw, with about 0.03 false alarms per hour and a median delay of 8 seconds. The key is a second sensor the driver can't spoof: the taximeter. Without labels, an Isolation Forest catches only 47.8 %. A random train/test split would have flattered the model: its average precision was 0.998 that way and 0.969 split by car. The detector now runs live in my taxi dispatch system, TaxiFlow. There it flagged both cheating cars in a simulated 15-minute run and none of the six honest ones.

## 1. The problem

In a taxi system the driver's phone reports the car's position. Dispatch sends each booking to the car that looks nearest, and a receipt can show the distance the GPS measured. A driver with a fake-location app can therefore gain in two ways:

- **Jump the queue:** claim to be near a popular pickup place and get the next customer.
- **Pad the trip:** make the GPS track zigzag, so the route looks longer than the one driven.

The question is the same as in my degree project on hydraulic valve monitoring: how does manipulated sensor data affect a system, and how can it be detected? There, the defence that worked best checked whether sensors agreed with each other. Here the two sensors are the phone's GPS and the taximeter. The taximeter is the car's own distance counter, and the phone can't change it.

## 2. Data: a simulator of taxi driving in Sundsvall

No public dataset has labelled GPS spoofing in taxis, so I built a simulator where the truth is always known.

- **Roads:** 29 places and junctions in and around Sundsvall, joined by 36 roads with speed limits of 40–110 km/h. Routes are the fastest ones by Dijkstra's algorithm.
- **Driving:** each driver has a speed habit and slows in curves and at red lights. Acceleration is capped at 1.8 m/s², and positions follow exact constant-acceleration kinematics. A shift alternates customer trips, waiting and driving to taxi ranks.
- **The phone:** a report every 1, 2 or 4 seconds, about 3 % of them lost. The error wanders slowly (Gauss–Markov, σ = 3 m), so a standing car appears to move.
- **Harmless disturbances** a detector must ignore: multipath near tall buildings (15–60 m off for up to 25 s) and outages in parking garages and under bridges.
- **The taximeter:** the true distance with a ±1 % calibration error, in 10 m steps.

The dataset has 12 cars × 10 days × 4-hour shifts: 923,213 reports, of which 3.7 % are under attack.

## 3. Seven attacks, two kinds of tool

| Attack | What the driver gains | Strength |
|---|---|---|
| Jump: teleport for 10–90 s | Looks nearest | 500–5000 m |
| Offset: the track moved | Looks nearer | 30–400 m |
| Drift: the position slides away | The same, harder to notice | 0.3–3 m/s |
| Replay of an old recording | Hides where the car is | — |
| Freeze: the position stops | Hides movement | 60–600 s |
| Inflate: zigzag on a customer trip | A longer receipt | 10–60 m |
| Time shift: the true track, late | Hides where the car is now | 10–120 s |

Half of the attacks use a **naive tool**, like many mock-location apps: it reports speed 0 and the same accuracy every time. The other half use a **careful tool**. It reports believable accuracy and a smooth speed, and it eases in over 20–60 seconds instead of jumping. A detector that only spots the naive tool's fingerprint is not worth much.

## 4. Detectors

**Rules.** Eight checks against physics and the taximeter, each with a reason in Swedish that a traffic controller can act on. For example, the *hop* rule asks whether the GPS jumped further than the taximeter counted. The *longer* rule asks whether the GPS path is more than 25 % longer than the distance driven. The *lag* rule cross-correlates the two speed profiles to find a track that runs late. Margins use the phone's own accuracy estimate, so multipath the phone knows about raises no alarm.

**Random Forest.** 68 features per report, all computed from the past only: GPS distance against the taximeter over 30 s to 4 min, reported speed against the taximeter's speed, the track's sideways spread, accuracy statistics, and the rules' own measurements. What the car was doing and where it was are left out on purpose. In the simulator attacks happen only in some phases, and a model could learn that shortcut.

**Isolation Forest.** Unsupervised: it is trained on normal driving only and flags anything unusual.

**Combined.** An alarm if the rules or the Random Forest raise one.

## 5. An evaluation that can't flatter itself

- **Split by car.** Cars 1–4 train, cars 5–6 choose each detector's threshold and cars 7–12 test. No car appears in two groups.
- **The same false-alarm budget for every detector.** Each threshold is the lowest that keeps false alarms on cars 5–6 at most 0.03 per hour, and normal time under alarm under 0.5 %.
- **Scoring by attack, not by report.** An attack counts as caught if an alarm starts within it or up to 60 s after it. False alarms are counted only outside attacks. A separate experiment inserts each attack 40 times per strength and tool into clean drives, to find the weakest attack each detector can catch.

## 6. Results

| Detector | Attacks caught | False alarms per hour | Median delay |
|---|---:|---:|---:|
| Rules | 94.0 % | 0.015 | 12 s |
| Random Forest | 99.3 % | 0.015 | 10 s |
| Isolation Forest | 47.8 % | 0.035 | 82 s |
| **Rules + Random Forest** | **99.3 %** | 0.031 | 8 s |

*Test cars 7–12: 259 hours of driving, 134 attacks.*

![Detection rate against attack strength, careful tool](figures/ml_strength.png)

- **The naive tool is always caught** by every detector except the Isolation Forest.
- **Machine learning adds most on careful, weak attacks.** With the Random Forest added, a 50 m offset is caught 72 % of the time instead of 12 %. A 5-second time shift goes from 5 % to 100 %, and a 20 m zigzag from 18 % to 75 %.
- **The rules are better at teleports.** They catch 95 % of 100 m jumps against the forest's 52 %, because the hop rule reacts to a single report. That is why the combination is the best detector.
- **The model found a missing rule.** Its strongest feature is the gap between the phone's reported speed and the taximeter's speed. A late track reports the speed of seconds ago, and when a car pulls away from a red light that differs from the taximeter's speed by up to 9 m/s. My rules never compared the two.
- **Still out of reach:** 20 m offsets, 0.1 m/s drift and 5 m zigzags sit inside ordinary GPS noise. Catching them needs information the system doesn't have, such as a street map.

**Leakage.** The same Random Forest reaches an average precision of 0.998 when reports are split at random, and 0.969 when split by car. Neighbouring reports from one drive are nearly identical, so a random split tests on drives the model has already seen. The gap is smaller than in my degree project (97 % against 45 %), because here all cars drive the same kind of trips, but it points the same way.

## 7. Live in TaxiFlow

GPS Guard is an installable Python package with one live class, `LiveDetector`. It takes a car's last ten minutes and answers whether the GPS looks spoofed right now, and why. It raises an alarm only if something fired in the last 8 seconds, so an old jump doesn't keep the alarm on.

TaxiFlow stores every position report with the taximeter reading and checks each car a few times a minute. One check takes about 10 ms with the rules and 30 ms with the model. Receipts now take their distance from the taximeter. A ride whose GPS route is more than 15 % (+100 m) longer than the taximeter's is flagged for traffic control.

A live run had 8 simulated cars for 15 minutes, 2 of them cheating. Both cheaters were flagged within seconds of each fake jump, and none of the six honest cars. All 3 of the cheaters' customer trips were flagged, with GPS routes 55–87 % longer than the taximeter's. None of the 13 honest trips were flagged.

![TaxiFlow's traffic control with a critical GPS alarm](figures/taxiflow-live.png)

## 8. Mistakes I found in my own work

- **The model learnt my simulator.** The careful tool first took its speed straight from noisy positions, so its speed jumped 4 km/h between reports against a real phone's 1.5. The first Random Forest learnt to spot that artefact. The tool now reports a smooth speed, and every number was rerun.
- **A look into the future.** The speed comparison used a centred moving average and the next second's position, a few seconds a live system doesn't have. All features now look backwards only. A test changes the future and checks that no earlier feature moves.
- **A loophole in the scoring.** An alarm that never stopped could merge with an attack into one episode and count as no false alarm at all. False alarms are now counted only outside attacks, and normal time under alarm is capped.
- **Smoothing across gaps.** The first rules smoothed positions over three reports. Across a 24-second gap at 95 km/h that mixed points 600 m apart and looked like a jump, giving 1.2 false alarms per hour. The rules now use raw positions, and a regression test drives through a gap.

## 9. Limitations and next steps

- **The data is simulated,** and the attacks are my own models of what spoofing apps do. The attack strengths are drawn from wide ranges and the careful tool hides the obvious fingerprint, but a model tuned on a simulator may still overfit it. The next step would be to run GPS Guard silently on real drives for a few weeks, with alarms logged but not acted on, and count its false alarms.
- **A street map would close the biggest gap.** A track that runs parallel to the road, 20 m beside it, breaks no physics. Only a map can tell that it is off the road.
- **The reported-speed check should become a rule.** The model pointed to it, and a rule is easier to explain to a traffic controller.
- **Results vary slightly between computers.** The same seed gives the same data on one machine, but Windows and Linux differ in the last decimals. The conclusions stay the same.
