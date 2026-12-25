"""Allow `python -m creditiq` entry point."""

from creditiq.main import main

if __name__ == "__main__":
    raise SystemExit(main())