#!/bin/bash
# Stop (not terminate) a RunPod pod from inside it, with the pod's own key from PID 1's environment; nothing secret
# is printed. Copy results/ off the machine first if its disk is erased on stop.
export $(tr '\0' '\n' < /proc/1/environ | grep -E '^(RUNPOD_API_KEY|RUNPOD_POD_ID)=' | xargs)
runpodctl stop pod "$RUNPOD_POD_ID"
