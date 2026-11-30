# Development contract

- Entity IDs are monotonic within a world. Parent references must refer to live entities at creation.
- Destruction marks a subtree immediately invalid, but its data remains readable until flush.
- Notify observers before physical removal; remove descendants before ancestors. Repeated destroy requests are idempotent. Callback-created requests are handled in later bounded rounds.
- Callbacks must not throw or recursively flush; exceptions are not transactional in this toy engine.
- Editor commands and RPC use the same implementation. Runtime play uses a copied world. Stop discards runtime changes.
- Expose only allowlisted operations. Keep test and contract modifications separately reviewable.
- Run python -m unittest -v before proposing a merge. A reviewer should provide a concrete failing scenario and independently inspect the contract. Human approval is required for changes to contracts or tests.
