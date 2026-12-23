# Persistence format

serialize_state() and recover_state() implement a versioned, checksummed
snapshot for the authoritative runtime state.

Layout (little-endian, all integers raw):

- magic: 4 bytes "DFST"
- uint32 persistence version (kPersistenceVersion)
- uint64 coordinator epoch
- uint64 next_sequence id, uint64 next_dispatch id
- uint64 sequence count, then per-sequence records:
  sequence id, request id, current attempt id, tenant id, model id, revision id,
  prompt length, max generation length, generated count, generation, generated,
  committed, current length, deadline (ns), priority, latency class, state,
  KV StateDescriptor (id, generation, bytes held, estimated growth, owner tag),
  attempt count, then the committed-state digest and accepted-generation record.
  Version 4 adds, per sequence: adapter id, device constraint, sampling metadata,
  the state's device and access version, tenant weight, per-token latency target
  and arrival time. Version 5 adds, per sequence: the first attempt id, the
  estimated KV growth per token and the backend that made the committed steps.
  Version 3 and 4 snapshots are still read; the later fields keep their
  defaults.
- uint64 terminal-idempotency record count, then (sequence id, terminal state).
- the pending grant records and the receipt count, then (version 5) the clock
  reading at the time of the snapshot.
- uint32 CRC-32 of all preceding bytes.

On recovery the fabric verifies magic, version, and CRC before mutating any
state. Truncation, corruption, a bad magic, an unknown version, or a checksum
mismatch is rejected with a structured error and no state is mutated. Non-terminal
sequences are rebuilt; formerly-running remote work is reconciled (in-flight
authority cleared, reservations released, sequence re-queued). Stale worker
authority is never restored as current. Derived counters are recomputed from the
restored sequences. Terminal idempotency records are preserved so duplicates are
rejected after recovery.

Dispatch and grant ids continue far above the saved ones, so a late result of
work handed out after the snapshot never matches new work. When the clock reads
less than at the time of the snapshot, because the machine was restarted,
deadlines and arrival times move with it. The time in between is not counted.

FilePersistence keeps one file per scope and replaces it in one step. A scope
with characters that a file name cannot hold gets a hash at the end of the name.
