"""Verify the published evaluator's source and protocol locks without a model."""

from .martian_bench.config import load_config, require_valid
from .martian_bench.runners.mixed import PROFILE, standard_lock


def main() -> int:
    for external in (False, True):
        standard_lock(external=external)
    config = load_config(PROFILE)
    require_valid(config)
    print("Local and API release source locks verified; local profile valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
