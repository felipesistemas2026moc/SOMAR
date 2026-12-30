# Trust boundaries

SOMAR is a research application. Use isolated, trusted networks and machines under your control. Do not expose the dashboard, RPC service, model server, SSH or WinRM endpoints by changing firewall policy for a test. Use an existing private VPN for an off-site worker. A worker can observe data it processes.

- Treat the loopback Studio URL and invitation as secrets. A user with management access can select model paths and start local or remote processes.
- Read any JSON plan before running it. SSH and WinRM stages can launch programs on a remote machine under the authorized account. Configure authentication outside the plan. Keep SSH host verification enabled. Decline unexpected credential dialogs.
- Only load trusted executables, native modules and GGUFs. Confirm checksums and review model terms. Resource estimates do not enforce a hard memory or temperature limit.
- Avoid sensitive prompts during experiments. The learning stores use hashed keys and numerical decisions. Exported profiles, terminal output, benchmarks and caches can still contain sensitive machine or workload information. Inspect them before sharing. Use `SOMAR_HISTORY=0` on each host to turn off persistent learning.
- End sessions after use. No automatic network exposure, cloud provisioning or permission changes are required.

Please report reproducible security issues privately to the maintainer. Never post live credentials, invitations or data from real deployments to a public issue.
