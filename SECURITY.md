# Security policy

## Supported versions

Only the latest tagged version gets security fixes. There are no backports.

## Reporting a vulnerability

Report a vulnerability privately through GitHub:
<https://github.com/siherrmann/gpuer/security/advisories/new>. Please do not open a public issue for it.

Say which version and platform (CPU, Metal, CUDA, ROCm) is affected, what an attacker controls, and how
to reproduce it, best with the smallest input that shows it.

- We do our best to answer within 7 days and say whether the report is accepted.
- An accepted vulnerability is fixed in a new version, and disclosed in a GitHub security advisory once that
  version is out, at the latest 90 days after the report. You are credited there if you want to be.

## What counts as a vulnerability

gpuer runs in the process of its caller and has no network side. What it must withstand is a checkpoint, a state
file or a chunk store record made by someone else: one that makes gpuer read or write outside a buffer, on the host
or on the device, allocate without a bound or run code is a vulnerability. The boundary and what protects it are
described under [Security model](README.md#-security-model).
