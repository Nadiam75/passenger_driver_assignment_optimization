"""Compatibility runner for the ride_assignment package."""

import logging

from ride_assignment import run_assignment


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    metrics = run_assignment("DataScientist-Task-Final.xlsx")
    logging.info(
        "Finished. distance=%.2f km vehicles_used=%s computation_time=%.3f s map=%s",
        metrics["total_distance_km"],
        metrics["vehicles_used"],
        metrics["computation_time_s"],
        metrics["output_map"],
    )


if __name__ == "__main__":
    main()
