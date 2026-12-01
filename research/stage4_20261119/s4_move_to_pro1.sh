#!/usr/bin/env bash
# Move pending queue jobs from pro5000-2 to pro5000-1 (2026-11-20): under the queue lock, each named job leaves pro5000-2's
# pending/ for queue/moved_to_pro1/ (so no pro5000-2 worker can take it), is copied (small scripts, via the Mac) into
# pro5000-1's queue/hold/ (released to its workers by s4_chain1b.sh, or pending/ with --pending), then verified.
# Usage (on the Mac): s4_move_to_pro1.sh [--pending] PATTERN   (grep -E pattern on pending job names)
set -e
dest=hold; [ "$1" = "--pending" ] && { dest=pending; shift; }
pat=$1
tmp=$(mktemp -d)
ssh pro5000-2 "cd ~/superdex/stage4_20261119/queue && mkdir -p moved_to_pro1 && flock .lock bash -c 'for f in \$(ls pending | grep -E \"$pat\"); do mv pending/\$f moved_to_pro1/\$f && echo \$f; done'" > $tmp/list
n=$(wc -l < $tmp/list | tr -d " ")
[ "$n" -gt 0 ] || { echo "no pending jobs match $pat"; exit 0; }
for f in $(cat $tmp/list); do scp -q "pro5000-2:superdex/stage4_20261119/queue/moved_to_pro1/$f" "$tmp/$f"; done
ssh pro5000-1 "mkdir -p ~/superdex/stage4_20261119/queue/$dest ~/superdex/stage4_20261119/queue/incoming"
for f in $(cat $tmp/list); do scp -q "$tmp/$f" "pro5000-1:superdex/stage4_20261119/queue/incoming/$f"; done
ssh pro5000-1 "cd ~/superdex/stage4_20261119/queue && for f in $(tr '\n' ' ' < $tmp/list); do mv incoming/\$f $dest/\$f; done; ls $dest | wc -l"
echo "moved $n jobs to pro5000-1 $dest"
rm -rf $tmp
