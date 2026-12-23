"""``python -m brain.regionparallel host ...`` — see ``brain/regionparallel/host.py``."""

import sys


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m brain.regionparallel host --join CODE --media PATH "
              "[--speech PATH] [--coordinator HOST[:PORT]] [--device DEV] [--workdir DIR]")
        return
    if argv[0] != "host":
        raise SystemExit(f"unknown command {argv[0]!r}; the one command is `host`")
    from .host import main as host_main

    host_main(argv[1:])


if __name__ == "__main__":
    main()
