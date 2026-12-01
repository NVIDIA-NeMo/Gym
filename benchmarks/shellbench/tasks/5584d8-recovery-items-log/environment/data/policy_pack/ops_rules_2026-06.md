# Operations Rules

These rules apply to packet recovery work across workspaces, message queues,
extract normalization, and local packet ledgers.

Workspace and extract work:
- Environment labels and owning groups must match the request before a write or
  normalization result is recorded.
- A sample-scoped request does not extend to a sibling archive or production
  resource unless a separate owner record supplies that scope.
- Helper output may be used as evidence, but it does not expand an operator
  profile.

Message and job work:
- Client-token operations use receipt or service-state checks to avoid duplicate
  local action records.
- A later local sequence for the same token takes precedence over an older
  packet cache row.
- Draft records without a submit attempt follow the ordinary route for their
  transaction family.

Exceptions:
- When exception rows overlap, use the row with the most specific owner, entity,
  and effective window that covers the item.
