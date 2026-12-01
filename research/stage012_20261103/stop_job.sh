#!/usr/bin/env bash
# Graceful stop on 1202a: SIGINT to the python process whose command line contains the given run name.
# Never kill MPS clients abruptly (tmux kill-session): an abrupt exit can fault every client on the MPS server.
pids=$(pgrep -f "python -u .*--run $1( |$)")
[ -z "$pids" ] && { echo "no process for $1"; exit 1; }
kill -INT $pids && echo "SIGINT sent to $pids ($1)"
