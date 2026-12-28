#!/usr/bin/env python3
"""Build the LoCoMo observation corpus: one memory line per observation fact.

This is the second corpus used in the tables. It reads the `observation` field that
ships inside data/locomo10.json (a dict keyed session_N_observation, each mapping a
speaker to a list of [fact_text, dia_id] pairs) and prints one line per fact.

    python facts_from_observations.py conv-26            # print the lines
    python facts_from_observations.py conv-26 > obs_conv-26.txt

DO NOT prefix the session date onto these lines. See the trap in README.md: doing so
inflates answer containment from 11.7% to 20.1% and drops the refusal rate from 51.1%
to 42.4%, purely by putting date tokens into text that is then graded against
date-bearing gold answers.
"""
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "locomo10.json"


def lines_for(sample_id: str):
    data = json.load(open(DATA))
    sample = next(s for s in data if s["sample_id"] == sample_id)
    out = []
    for key in sorted(sample["observation"], key=lambda k: int(re.findall(r"\d+", k)[0])):
        for _speaker, facts in sample["observation"][key].items():
            for fact in facts:
                out.append(fact[0].strip())
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python facts_from_observations.py <sample_id>")
    for line in lines_for(sys.argv[1]):
        print(line)
