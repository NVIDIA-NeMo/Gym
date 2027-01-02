#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Print the digest that keys an Auto Ontology catalog build's cache by its models.
#
#   models_settings_digest.sh MODELS_ENV
#
# BuildKit leaves a secret's contents out of the cache key, so the catalog builds take this digest of MODELS_ENV as a
# build argument. Each key is cut to its type (sk-, nvapi-), which picks Auto Ontology's default models: another model,
# endpoint or key type rebuilds the catalog, and a new key of the same type does not. No key reaches the digest.
# The digest sorts the lines, so a setting given twice would hash the same in either order although the catalog build
# keeps the last one: a setting given twice is refused.
set -euo pipefail

MODELS_ENV="${1:?usage: models_settings_digest.sh MODELS_ENV}"
DUPLICATES="$(sed -E -e '/^[[:space:]]*(#|$)/d' -e '/=/!d' -e 's/^[[:space:]]*([^=]*[^=[:space:]])[[:space:]]*=.*$/\1/' \
  "$MODELS_ENV" | sort | uniq -d | paste -sd ' ' -)"
if [[ -n "$DUPLICATES" ]]; then
  echo "$MODELS_ENV sets $DUPLICATES more than once; set each setting once." >&2
  exit 1
fi
sed -E -e '/^[[:space:]]*(#|$)/d' \
  -e 's/^([^=]*(KEY|TOKEN|SECRET|PASSWORD)[^=]*=)[[:space:]]*([a-z]+-)?.*$/\1\3/' \
  "$MODELS_ENV" \
  | sort | sha256sum | cut -d' ' -f1
