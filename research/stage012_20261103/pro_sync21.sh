#!/usr/bin/env bash
# pro5000-2 -> pro5000-1 over the private network (~2 GB/s): one-shot netcat bound to pro5000-1's private address,
# no keys and nothing through the Mac. Run from the Mac: pro_sync.sh PATH... (relative to ~/superdex, or ~/assets/...)
# Each call opens one listener on pro5000-1, streams one tar from pro5000-2 into it, then checks the file count.
set -e
port=$((40000 + RANDOM % 20000))
ssh -o BatchMode=yes pro5000-1 "tmux new-session -d -s sync_$port 'cd ~/superdex && timeout 900 nc -l -s 172.21.16.12 -p $port < /dev/null | tar xf - ; echo done > /tmp/pro_sync_$port'"
sleep 2
ssh -o BatchMode=yes pro5000-2 "cd ~/superdex && tar cf - $* | timeout 900 nc -N 172.21.16.12 $port"
for i in $(seq 1 60); do ssh -o BatchMode=yes pro5000-1 "test -f /tmp/pro_sync_$port && rm /tmp/pro_sync_$port" && break; sleep 2; done
a=$(ssh -o BatchMode=yes pro5000-2 "cd ~/superdex && find $* -type f | wc -l")
b=$(ssh -o BatchMode=yes pro5000-1 "cd ~/superdex && find $* -type f | wc -l")
echo "files pro5000-2 $a pro5000-1 $b"
