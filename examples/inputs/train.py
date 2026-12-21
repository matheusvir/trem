import argparse
import json
import os

from helper import summarize


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    result = summarize(a.seed)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(result, f)
    print(f"done value={result['value']}")


if __name__ == "__main__":
    main()
