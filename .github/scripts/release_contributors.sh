#!/usr/bin/env bash
# Prints a "Contributors" section for release notes, thanking everyone who authored a merged
# pull request, or an issue closed by one, between two refs. The maintainer and bots are left
# out. Prints nothing if nobody is left.
#
# Usage: release_contributors.sh <previous-ref> <target-ref>
# Needs GITHUB_REPOSITORY (owner/name) and a GH_TOKEN that gh can use.
set -euo pipefail

REPO="${GITHUB_REPOSITORY:?set GITHUB_REPOSITORY to owner/name}"
FROM="$1"
TO="$2"
OWNER="${REPO%%/*}"
NAME="${REPO#*/}"

fetch_chunk() {
  local idx=0 fields="" sha
  for sha in "$@"; do
    fields="${fields}
      c${idx}: object(oid: \"${sha}\") {
        ... on Commit {
          associatedPullRequests(first: 5) {
            nodes {
              merged
              author { login }
              closingIssuesReferences(first: 20) { nodes { author { login } } }
            }
          }
        }
      }"
    idx=$((idx + 1))
  done
  [ -n "$fields" ] || return 0
  gh api graphql -F owner="$OWNER" -F name="$NAME" -f query="
    query(\$owner: String!, \$name: String!) {
      repository(owner: \$owner, name: \$name) {
        ${fields}
      }
    }" --jq '
      .data.repository[]?
      | .associatedPullRequests.nodes[]?
      | select(.merged == true)
      | [.author.login] + [.closingIssuesReferences.nodes[].author.login]
      | .[] | select(. != null)'
}

chunk=()
logins=$(
  {
    while IFS= read -r sha; do
      [ -n "$sha" ] || continue
      chunk+=("$sha")
      if [ "${#chunk[@]}" -ge 50 ]; then
        fetch_chunk "${chunk[@]}"
        chunk=()
      fi
    done < <(git rev-list "$FROM..$TO")
    if [ "${#chunk[@]}" -gt 0 ]; then
      fetch_chunk "${chunk[@]}"
    fi
  } | sort -fu
)

thanked=()
for login in $logins; do
  case "$login" in
    "$OWNER" | *\[bot\] | Copilot | copilot-* | github-actions) continue ;;
  esac
  thanked+=("@$login")
done

if [ "${#thanked[@]}" -eq 0 ]; then
  exit 0
fi

if [ "${#thanked[@]}" -eq 1 ]; then
  names="${thanked[0]}"
else
  last="${thanked[${#thanked[@]}-1]}"
  rest=("${thanked[@]:0:${#thanked[@]}-1}")
  names="$(printf '%s, ' "${rest[@]}")"
  names="${names%, } and $last"
fi

printf '\n### Contributors\n\nThanks to %s for the issues and pull requests that went into this release.\n' "$names"
