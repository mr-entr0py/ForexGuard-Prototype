"""
ForexGuard: Streaming Entry Point.

Usage:
    python -m streaming.run                          # benchmark mode (fast)
    python -m streaming.run --mode realtime --speed 10  # 10x realtime
    python -m streaming.run --max-events 5000        # first 5000 events
    python -m streaming.run --no-llm                 # disable LLM summaries
"""

import argparse
from .processor import StreamProcessor


def main():
    parser = argparse.ArgumentParser(description="ForexGuard Streaming Pipeline")
    parser.add_argument(
        "--mode",
        choices=["benchmark", "realtime"],
        default="benchmark",
        help="Processing mode (default: benchmark)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="Speed factor for realtime mode (0=no delay, 10=10x, default=0)",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Max events to process (default: all)",
    )
    parser.add_argument(
        "--no-llm", action="store_true", help="Disable LLM risk summaries"
    )

    args = parser.parse_args()

    # Override speed for benchmark mode
    if args.mode == "benchmark":
        args.speed = 0.0
    elif args.speed == 0.0:
        args.speed = 1.0  # default realtime speed

    processor = StreamProcessor(
        mode=args.mode,
        speed=args.speed,
        max_events=args.max_events,
        llm_enabled=not args.no_llm,
    )

    processor.run()


if __name__ == "__main__":
    main()
