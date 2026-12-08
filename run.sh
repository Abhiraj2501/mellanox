#!/usr/bin/env bash
# This Desktop copy is synced to iCloud and its files get offloaded (emptied).
# The working project lives in ~/melanox — forward everything there.
echo ">> Using the working copy in ~/melanox"
exec "$HOME/melanox/run.sh" "$@"
