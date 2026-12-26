# Telemetry contract pin

[medtech-telemetry-contract](https://github.com/chaithubk/medtech-telemetry-contract) owns the
message schemas. This repo keeps no copy, only `contract-pin.json`: the release tag, its
commit and the schemas this service uses. One pin covers vitals, predictions and alarms.

| Where the schemas are needed | How they get there |
|---|---|
| Tests and local runs | `scripts/contract_schemas.py` downloads them once into `.contract-schemas/<commit>/`, which git ignores |
| Container image | The `contract` stage of the `Dockerfile` downloads them while the image is built |
| Device image | The `medtech-system` recipe in medtech-device-os installs them from the contract repo |

Every download uses the pinned commit, never a branch or tag, and each file must match its
SHA-256 in the pin. Nothing is downloaded at runtime.
The service does not start if a schema is missing.

## Update the pin

Do not edit the pin by hand. A contract release starts the **Update Telemetry Contract** workflow,
which opens a PR. A weekly check catches missed releases. You can also start the workflow yourself
and give it a tag.

The device pins the contract in its own recipe, so update medtech-device-os in the same milestone.
See [docs/contract-pinning.md](../docs/contract-pinning.md) for the merge policy.
