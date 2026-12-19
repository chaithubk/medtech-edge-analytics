# Telemetry Contract Pinning

This repository consumes telemetry as an external interface and pins a specific
contract revision.

## What Is Pinned

The active contract revision is identified by:

- Tag: `contracts/vitals/contract-pin.json` -> `tag`
- Commit SHA: `contracts/vitals/contract-pin.json` -> `commit_sha`
- Canonical schema path in contract repo: `schemas/vitals/vitals.schema.json`

Vendored artifacts in this repository:

- `contracts/vitals/contract-pin.json`
- `contracts/vitals/vitals.schema.json`
- `contracts/vitals/vitals.schema-manifest.yml`

## Runtime Behavior

Runtime validation is version-aware and safe across revisions:

Rule: ADR 0003 in medtech-telemetry-contract, implemented by `src/utils/contract_version.py`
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

Compatibility class comes from the vendored manifest and governs merge policy:

- `PATCH`: tests must pass; may auto-merge.
- `MINOR`: human review required.
- `BREAKING`: human review + migration checklist required.

## How To Upgrade

1. Run workflow `Vendor Telemetry Contract` and choose target tag.
2. The workflow vendors canonical schema + manifest and pins commit SHA.
3. Review generated PR labels:
   - `contract-update`
   - `compat:patch|minor|breaking`
4. Run/verify CI, especially contract tests:
   - `tests/test_contract_schema_v2.py`
   - `tests/test_contract_evolution.py`
   - `tests/test_contract_compat.py`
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
