#!/usr/bin/env bash
# Vercel's "Ignored Build Step", run from web/ (the project's root directory) before each build.
# The exit code is inverted from the usual sense: exit 0 = skip this build, exit 1 = build.
# Build when there is no previous deploy to compare with (first deploy, or its commit is not in
# Vercel's shallow clone), or when web/ or the shared files it imports from common/ changed.
prev="${VERCEL_GIT_PREVIOUS_SHA:-}"
if [ -z "$prev" ] || ! git cat-file -e "${prev}^{commit}" 2>/dev/null; then
  echo "no previous deploy commit to compare with: build"
  exit 1
fi
if git diff --quiet "$prev" HEAD -- . ../../../common/web ../../../common/assets/fonts; then
  echo "nothing the site uses changed since ${prev:0:7}: skip"
  exit 0
fi
# changes, or git diff itself failed: build either way
echo "changes since ${prev:0:7}: build"
exit 1
