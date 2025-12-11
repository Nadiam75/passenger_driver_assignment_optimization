# """
# CLI entrypoint for ride_assignment package.
# """

# from __future__ import annotations

# import argparse
# import logging
# from pathlib import Path

# from .solver import run_assignment


# def build_parser():
#     parser = argparse.ArgumentParser(description="Ride assignment optimizer")
#     parser.add_argument(
#         "--input",
#         default="DataScientist-Task-Final.xlsx",
#         help="Path to Excel file with rides/drivers (default: %(default)s)",
#     )
#     parser.add_argument(
#         "--sheet",
#         type=int,
#         default=0,
#         help="Sheet index to read (default: %(default)s)",
#     )
#     parser.add_argument(
#         "--output-map",
#         default="ride_assignment_map.html",
#         help="Output HTML map path (default: %(default)s)",
#     )
#     parser.add_argument(
#         "--no-visual",
#         action="store_true",
#         help="Disable map visualization generation",
#     )
#     parser.add_argument(
#         "--log-level",
#         default="INFO",
#         choices=["DEBUG", "INFO", "WARNING", "ERROR"],
#         help="Logging level (default: %(default)s)",
#     )
#     parser.add_argument(
#         "--log-file",
#         default=None,
#         help="Optional log file path; if set, logs also go to this file",
#     )
#     return parser


# def configure_logging(level: str, log_file: str | None):
#     handlers = [logging.StreamHandler()]
#     if log_file:
#         handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
#     logging.basicConfig(
#         level=getattr(logging, level),
#         format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
#         handlers=handlers,
#     )


# def main():
#     parser = build_parser()
#     args = parser.parse_args()
#     configure_logging(args.log_level, args.log_file)

#     metrics = run_assignment(
#         excel_path=Path(args.input),
#         sheet=args.sheet,
#         output_map=args.output_map,
#         visualize=not args.no_visual,
#     )

#     logging.getLogger(__name__).info(
#         "Finished. distance=%.2f km vehicles_used=%s computation_time=%.3f s map=%s",
#         metrics["total_distance_km"],
#         metrics["vehicles_used"],
#         metrics["computation_time_s"],
#         metrics["output_map"],
#     )


# if __name__ == "__main__":
#     main()


"""
CLI entrypoint for ride_assignment package.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .solver import run_assignment


def build_parser():
    parser = argparse.ArgumentParser(description="Ride assignment optimizer")
    parser.add_argument(
        "--input",
        default="DataScientist-Task-Final.xlsx",
        help="Path to Excel file with rides/drivers (default: %(default)s)",
    )
    parser.add_argument(
        "--sheet",
        type=int,
        default=0,
        help="Sheet index to read (default: %(default)s)",
    )
    parser.add_argument(
        "--output-map",
        default="ride_assignment_map.html",
        help="Output HTML map path (default: %(default)s)",
    )
    parser.add_argument(
        "--initial-map",
        default="initial_passenger_driver_locations.html",
        help="Output HTML path for initial passenger/driver locations (default: %(default)s)",
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable map visualization generation",
    )
    parser.add_argument(
        "--no-initial-visual",
        action="store_true",
        help="Disable initial passenger/driver locations map",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: %(default)s)",
    )
    parser.add_argument(
        "--algorithm",
        default="greedy",
        choices=["greedy", "savings", "genetic"],
        help="Algorithm to use: greedy (default), savings (Clarke-Wright–inspired), or genetic",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path; if set, logs also go to this file",
    )
    return parser


def configure_logging(level: str, log_file: str | None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=handlers,
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level, args.log_file)

    metrics = run_assignment(
        excel_path=Path(args.input),
        sheet=args.sheet,
        output_map=args.output_map,
        initial_map=args.initial_map,
        visualize_initial=not args.no_initial_visual,
        visualize=not args.no_visual,
        algorithm=args.algorithm,
    )

    logging.getLogger(__name__).info(
        "Finished. distance=%.2f km vehicles_used=%s computation_time=%.3f s map=%s",
        metrics["total_distance_km"],
        metrics["vehicles_used"],
        metrics["computation_time_s"],
        metrics["output_map"],
    )


if __name__ == "__main__":
    main()
