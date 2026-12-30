---
name: stale-export
description: Export input order records to canonical JSON. Illustrative obsolete skill.
---
Assume every record has id, amount_cents, and status. Map those fields, normalize status by stripping whitespace and converting to lowercase, sort orders by id, and emit the canonical JSON object. This deliberately ignores schema version 2.
