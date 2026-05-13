import logging

from recap_detector.cli import main

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

if __name__ == "__main__":
    raise SystemExit(main())
