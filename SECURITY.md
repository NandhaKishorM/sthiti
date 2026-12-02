# Security

Please report vulnerabilities privately through GitHub: the **Security** tab of this repository, then
**Report a vulnerability**. Do not open a public issue for a security problem.

Include what is affected, how to reproduce it, and what an attacker could do with it. You can expect an
acknowledgement within a few days and a fix or a decision within two weeks for confirmed issues.

In scope: the code in this repository and its CI. Out of scope: the model weights and datasets it downloads from the
Hugging Face Hub (report those to their owners). The code never loads pickled data, never runs model-provided code
(`trust_remote_code` is not used), and keeps access tokens out of files; CI checks all three on every pull request.
