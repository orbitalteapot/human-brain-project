"""The robot role's health (deploy/compose.robot.yaml): its status file says the safety layer
runs and the bridge accepts a being (or has one). Exit 0 when healthy, 1 with why when not."""

import json
import sys
import time

path = sys.argv[1] if len(sys.argv) > 1 else "/run/hbp-robot/status.json"
try:
    with open(path) as handle:
        status = json.load(handle)
except (OSError, ValueError) as error:
    print(f"no status: {error}")
    sys.exit(1)
fresh = time.time() - float(status.get("updated") or 0) < 30
healthy = status.get("safety") == "running" and status.get("bridge") in ("accepting", "connected") and fresh
if not healthy:
    print(f"bridge {status.get('bridge')}, safety {status.get('safety')}, "
          f"{'fresh' if fresh else 'stale'}: {status.get('refused') or ''}")
sys.exit(0 if healthy else 1)
