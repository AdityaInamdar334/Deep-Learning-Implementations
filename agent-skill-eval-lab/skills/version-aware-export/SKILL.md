---
name: version-aware-export
description: Normalize version 1 or 2 order exports into canonical JSON.
---
Inspect schema_version. For version 1 use id, amount_cents, status; for version 2 use order_id, amount_minor, state. Reject unsupported versions rather than guessing. Preserve ids and amounts. Strip whitespace and lowercase status. Sort by id, then emit {"orders": [...]} with fields id, amount_cents, status.
