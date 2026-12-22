#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# shellcheck disable=SC2016
gh api graphql --paginate -F owner="${GITHUB_REPOSITORY%/*}" -F repo="${GITHUB_REPOSITORY#*/}" \
    -F number="$PR_NUMBER" -f query='
    query($owner: String!, $repo: String!, $number: Int!, $endCursor: String) {
      repository(owner: $owner, name: $repo) {
        pullRequest(number: $number) {
          state
          isDraft
          baseRefName
          comments(first: 100, after: $endCursor) {
            nodes { body }
            pageInfo { hasNextPage endCursor }
          }
          timelineItems(itemTypes: [READY_FOR_REVIEW_EVENT, CONVERT_TO_DRAFT_EVENT], last: 1) {
            nodes { __typename }
          }
        }
      }
    }' | jq -ser --arg action "$PR_ACTION" '
    map(if .errors then error(.errors | tostring) else .data.repository.pullRequest end) as $pages
    | $pages[-1] as $pr
    | if $pr == null then error("Missing pull request")
      elif $pr.state != "OPEN" or $pr.isDraft != false or $pr.baseRefName != "main" then "ignore"
      elif $action == "opened" then
        if ($pr.timelineItems.nodes | length) == 0 then "draft" else "ignore" end
      elif $action != "ready_for_review" then "ignore"
      elif any($pages[].comments.nodes[];
        .body | test("^\\s*/review(-[a-z][a-z-]*)?(\\s|$)")) then "ready"
      else "draft" end'
