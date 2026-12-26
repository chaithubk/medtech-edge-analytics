# Telemetry Contract Pinning

This repository consumes telemetry as an external interface and pins a specific
contract revision.

## What Is Pinned

The active contract revision is identified by:

- Tag: `contracts/contract-pin.json` -> `tag`
- Commit SHA: `contracts/contract-pin.json` -> `commit_sha`
- Schema files in the contract repo: `contracts/contract-pin.json` -> `schemas`
- SHA-256 of each schema file: `contracts/contract-pin.json` -> `sha256`, checked on every download
  and reuse

This repository keeps no copy of the schemas. See
[contracts/README.md](../contracts/README.md) for how they reach tests and images.

## Runtime Behavior

Runtime validation is version-aware and safe across revisions:

Rule: ADR 0003 in medtech-telemetry-contract, implemented by `src/utils/contract_compat.py`
(copied unchanged from that repo's `helpers/python/`; shared vectors in `tests/vectors/`).

1. Read `payload.version`; it must be strict `MAJOR.MINOR.PATCH`, else reject.
2. Different MAJOR from the pin: reject (BREAKING).
3. Same MAJOR, MINOR at or below the pin: accept; unknown fields are rejected.
4. Same MAJOR, newer MINOR: accept with a warning, strip unknown fields, then validate.
5. Enforce all required fields and type/range checks from the pinned contract.

A release that changes the pinned contract MAJOR is a service MAJOR bump. Each release
declares its contract in the `org.medtech.contract.version` image label and a
`Contract:` line in the release notes.

If the contract schema file is missing or unreadable at startup, the service
exits with a fatal error.

## Compatibility Classes

Compatibility class comes from the manifest of the contract release and governs merge policy:

- `PATCH`: tests must pass; may auto-merge.
- `MINOR`: human review required.
- `BREAKING`: human review + migration checklist required.

## How To Upgrade

1. Run workflow `Update Telemetry Contract` and choose target tag.
2. The workflow pins the tag, its commit SHA and the hash of each schema.
3. Review generated PR labels:
   - `contract-update`
   - `compat:patch|minor|breaking`
4. Run/verify CI, especially contract tests:
   - `tests/test_contract_schema_v2.py`
   - `tests/test_contract_evolution.py`
   - `tests/test_contract_pin.py`
5. For `BREAKING`, complete migration checklist before merge.

## Safe vs Breaking Upgrades

Safe (usually no code changes):

- PATCH fix in schema validation logic.
- MINOR adding optional fields.
- MINOR adding enum members not consumed as strict assumptions.

Potentially breaking (code changes likely required):

- Required field added/removed/renamed.
- Field type changes.
- Contract MAJOR version bump.
- Enum changes that invalidate runtime assumptions.
