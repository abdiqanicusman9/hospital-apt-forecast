# hospital-apt-forecast

An attacker sits in a hospital network for weeks. Can the logs show where they will be next week?

They can, once the attacker starts to move around. In 30 simulated hospitals the models had never seen, the better one raised the alarm before the data theft in 22 of 22 cases, half of the time a month or more ahead, and never without an attacker.

The project covers the whole way: noticing the attack, finding data that leaves slowly, choosing the best reaction with the staff at hand, and not accusing innocent people on the way.

**[Replay four attacks day by day](https://abdiqanicusman9.github.io/hospital-apt-forecast/)** and guess before you look at the answer.

![One attack: fan-out, foreign systems and uploads over 120 days](docs/attack.png)

## The simulated hospital

52 machines, 84 people in 7 departments, 120 days, about 154,000 flows per hospital. In three of four hospitals there is an attacker who gets in, gains rights, moves to other machines, collects patient data and sends it out. How long each step takes and what comes next is different every time.

Normal life is noisy on purpose: backups at night, a weekly vulnerability scan, updates that call home on the minute, nurses helping out in other departments, night shifts, forgotten passwords, large honest uploads. The attacker causes less than 5% of the flows.

[data](data) has three days of one hospital as CSV.

## Two features for lateral movement

- **Fan-out ratio**: how many machines a computer reached through administration ports today, compared with its own usual number.
- **Cross-department score**: how many systems a person used for the first time that their department doesn't use, over two weeks.

How well each one alone separates days with lateral movement from quiet days (0.5 is a coin, 1.0 is perfect):

| | AUC |
|---|---:|
| Number of machines reached, without comparison | 0.58 |
| Fan-out ratio | 0.74 |
| Cross-department score | 0.77 |

The first version of the cross-department score looked at single days and scored 0.51. A nurse helping out opens one new system, and so does a stolen account on any one day. Only over two weeks do they differ.

## Which stage in a week?

Two models, trained on 72 hospitals, adjusted on 18 and tested once on 30 others:

- **chain** estimates today's stage with logistic regression and moves that belief a week ahead, using how attacks usually go on
- **forest** is a random forest that goes from the logs straight to the stage in a week

| | Macro F1 | Days right |
|---|---:|---:|
| Always the usual odds | 0.11 | 52% |
| chain | 0.35 | 65% |
| forest | 0.41 | 67% |
| Told today's true stage by somebody | 0.46 | 73% |

The last row is the interesting one. Even someone who knows exactly what the attacker is doing today gets only 0.46, because attackers don't follow a timetable. So the forest is closer to the possible maximum than 0.41 sounds.

As an alarm for data theft, the chain is better:

| | chain | forest |
|---|---:|---:|
| Alarm before the theft began | 22 of 22 | 17 of 22 |
| Days ahead, median | 32 | 18 |
| False alarms while no attacker was there | 0 | 0 |

**Both are nearly blind at the beginning.** Of 148 days that led to a fresh break-in, the forest recognised 10 and the chain 2. The alarm comes when the attacker starts to move around.

## Data leaving slowly

Theft happened on 263 of 123,552 machine-days. Time series analysis compares each machine with its own past and adds up small surprises. On top, a model learns from only 12 confirmed theft days and 150 normal ones. All methods may raise one false alarm per hospital and week.

| | Average precision | Thefts found |
|---|---:|---:|
| Fixed limit for bytes sent | 0.06 | 0 of 20 |
| Time series alone | 0.05 | 2 of 20 |
| Few labels, without time series | 0.13 | 8 of 20 |
| **Few labels, with time series** | **0.70** | **18 to 19 of 20** |
| The same plus self-training on unlabelled days | 0.35 | 13 of 20 |
| The same plus unlabelled days as normal | 0.65 | 18 of 20 |
| Every single day labelled | 0.89 | 20 of 20 |

Neither part is worth much without the other. And the usual advice, letting the model label the rest by itself, made it **worse in 10 of 10 tries**. Theft is so rare that a few wrong guesses outnumber the real cases, and then the model learns from its own mistakes.

Rows with few labels are the mean of 10 random choices of labels. The alarm came after 1.4 days (median), when 35% of the data was already gone on average.

![Uploads of the infected computer hour by hour](docs/theft.png)

## What to do about it

Tested on 200 made-up incidents with 16 hours of staff time:

- **What to do with each machine.** An integer programme chooses between leaving, patching, isolating and reinstalling, and never closes more than two machines of a department at once. Harm that remains: 41%. Going down the list by risk leaves 66% when reinstalling and 78% when isolating.
- **Which connections to cut.** A minimum cut keeps infected machines away from the patient database and stops 3% of normal traffic. Unplugging the infected machines stops 17%, unplugging the database 8%.

The costs behind this (harm per machine, hours per action) are my assumptions. With other numbers the plan changes, the method doesn't.

## Too much data to store

`stream.py` counts how many different machines somebody contacted without remembering them. For 600,000 flows it needs 122 KB instead of 21 MB, is off by 5% on average (19% at worst) and handles about 400,000 flows per second on my laptop, in plain Python.

## Fair to the night shift?

The usual rule "logins at night are suspicious" sounds harmless. Flagged within two months:

| | Innocent night staff | Innocent day staff | Stolen night accounts | Stolen day accounts |
|---|---:|---:|---:|---:|
| Three logins at night | 100% | 15% | 100% | 98% |
| Unusual for this person | 0% | 9% | **0%** | 85% |
| Foreign systems, ignores the clock | 2% | 2% | 89% | 92% |

The first rule accuses the whole night shift. Comparing people with their own habits looks like the fair answer, but then nobody notices when a night nurse's account is stolen. The rule that treats everyone the same is the one that doesn't look at the clock.

There were only 19 stolen night accounts, so 89% means 17 of them.

The analyst also doesn't need real names. `privacy.py` replaces them with a keyed hash. The analysis gives the same result, and only the holder of the key can look up a person.

## Run it

Python 3.12 or newer.

```
git clone https://github.com/abdiqanicusman9/hospital-apt-forecast
cd hospital-apt-forecast
pip install -r requirements.txt
python -m aptforecast forecast
```

The other parts are `sample`, `features`, `theft`, `respond`, `stream`, `privacy` and `figures`. Each takes about a minute or less and writes to [results](results).

`python -m pytest tests` checks among other things that no feature sees the future (cut the logs off at day 60, and the first 60 days must not change) and that the integer programme finds the same optimum as trying every combination.

## What this can't tell

- **Everything is simulated.** I wrote both the attacker and the hospital, so real networks will be harder. The comparisons between methods mean more than the numbers themselves.
- My first simulator was too easy: only the attacker ever contacted the patient database directly. I noticed it, added staff who run reports there, and did the final test on new hospitals.
- The attacker always comes in through the patient portal and never reacts to the defence.
- 30 test hospitals are few. The forest's lead over the chain in macro F1 is between 0.02 and 0.10.

The scenario, a long attack on a hospital's patient records, comes from a university case study. The code and all results are from December 2026.

MIT license.
