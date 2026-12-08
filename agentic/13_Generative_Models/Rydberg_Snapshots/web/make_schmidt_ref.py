"""Generate the N=15 Schmidt reference with chain.py and entangle.py."""

import json
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parent))

from chain import Chain
from entangle import S_vN, schmidt


def main():
    n = 15
    ch = Chain(n)
    states = ch.states.tolist()
    js_order = [state for state in range(1 << n) if (state & (state >> 1)) == 0]
    if states != js_order:
        raise ValueError("Python basis does not match the increasing integer order in makeChain")

    cases = []
    for delta in [-0.5, 0.5, 0.65, 2.0]:
        _, psi = ch.ground(delta)
        cuts = [
            {
                "cut": cut,
                "lambda2": schmidt(ch, psi, cut)[:20].tolist(),
                "S": S_vN(ch, psi, cut),
            }
            for cut in range(1, n)
        ]
        cases.append({"delta": delta, "psi": psi.tolist(), "cuts": cuts})

    reference = {"N": n, "states": states, "cases": cases}
    (WEB / "schmidt_N15_test.json").write_text(
        json.dumps(reference, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
