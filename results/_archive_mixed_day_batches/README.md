# Archived: first ladder run with mixed-day batches

These runs used ordinary shuffled batches that mixed as-of days. They are kept as the
evidence behind ADR-0005: with content features present, in-batch softmax learned to match
the event day encoded in point-in-time statistics instead of learning user–ad affinity,
and full-corpus recall collapsed below random. See `docs/adr/0005-day-stratified-batches.md`.
