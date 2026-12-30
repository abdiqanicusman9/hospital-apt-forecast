"""python -m aptforecast PART, where PART is one of

  sample    write three days of the made-up logs to data/
  features  how much the two hand-made features help on their own
  forecast  the stage of the attack in a week
  theft     data leaving slowly
  respond   what to do with which machine, which connections to cut
  stream    counting with little memory
  privacy   hidden names, and fairness towards the night shift
  figures   the pictures in docs/

Each part writes its numbers to results/ and takes about a minute or less.
"""
import json
import pathlib
import pickle
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent


def save(name, result):
    (ROOT / "results").mkdir(exist_ok=True)
    text = json.dumps(result, indent=2)
    (ROOT / "results" / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def main(part):
    if part == "sample":
        from .simulate import readable, simulate
        w = simulate(2000, 120)
        (ROOT / "data").mkdir(exist_ok=True)
        day = w.notes["first_day"]
        for name, table in readable(w).items():
            days = getattr(w, name).day
            table[days.between(day, day + (2 if name != "alerts" else 30)).to_numpy()].to_csv(ROOT / "data" / f"{name}.csv", index=False, lineterminator="\n")
    elif part == "features":
        from .forecast import feature_power
        save(part, feature_power(range(5100, 5130)))
    elif part == "forecast":
        from . import forecast
        result, chosen, test = forecast.run()
        save(part, result)
        (ROOT / ".cache").mkdir(exist_ok=True)
        keep = [dict(seed=w["seed"], attack=w["attack"], stage=w["stage"], **{k: m.predict(w) for k, (*_, m) in chosen.items()}) for w in test]
        (ROOT / ".cache" / "forecast.pickle").write_bytes(pickle.dumps(dict(result=result, hospitals=keep)))
    elif part == "theft":
        from . import exfil
        save(part, exfil.run())
    elif part in ("respond", "stream", "privacy"):
        module = __import__(f"aptforecast.{part}", fromlist=["run"])
        save(part, module.run())
    elif part == "figures":
        from .figures import draw
        draw(ROOT)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    start = time.time()
    main(sys.argv[1] if len(sys.argv) == 2 else "")
    print(f"{time.time() - start:.0f} seconds", file=sys.stderr)
