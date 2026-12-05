"""Time a no-cache Docker build plus the default run against the 180 s limit.

Runs on the host and needs only Python and Docker.
"""
import subprocess
import sys
import time

IMAGE = "yubi-challenge"
LIMIT_SECONDS = 180


def timed(command: list[str]) -> float:
    start = time.perf_counter()
    subprocess.run(command, check=True)
    return time.perf_counter() - start


def main() -> None:
    build = timed(["docker", "build", "--no-cache", "--pull", "--provenance=false",
                   "-t", IMAGE, "."])
    execute = timed(["docker", "run", "--rm", IMAGE])
    total = build + execute
    verdict = "within" if total <= LIMIT_SECONDS else "OVER"
    print(f"\nbuild {build:.0f} s + run {execute:.0f} s = {total:.0f} s "
          f"({verdict} the {LIMIT_SECONDS} s limit)")
    sys.exit(0 if total <= LIMIT_SECONDS else 1)


if __name__ == "__main__":
    main()
