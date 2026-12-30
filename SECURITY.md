# Trust boundaries

SOMAR is a research application. Use isolated, trusted networks and machines under your control. Keep the dashboard, RPC service, model server, SSH and WinRM endpoints off the public Internet. Use an existing private VPN for an off-site worker. A worker can observe data it processes.

- Treat the loopback Studio URL and invitation as secrets. A user with management access can select model paths and start local or remote processes.
- Read any JSON plan before running it. SSH and WinRM stages can launch programs on a remote machine under the authorized account. Configure authentication outside the plan. Keep SSH host verification enabled. Decline unexpected credential dialogs.
- Only load trusted executables, native modules and GGUFs. Confirm checksums and review model terms. Resource estimates do not enforce a hard memory or temperature limit.
- Avoid sensitive prompts during experiments. The learning stores use hashed keys and numerical decisions. Exported profiles, terminal output, benchmarks and caches can still contain sensitive machine or workload information. Inspect them before sharing. Use `SOMAR_HISTORY=0` on each host to turn off persistent learning.
- End sessions after use. The general manager and the separate Matrix research package have different setup requirements. The history switch above applies to the general manager.

## Matrix 1.3.0-rc1

- Review [setup](docs/MATRIX.md), [the Windows helper](research/mesh_server.ps1) and [the Linux helper](research/chat_engine.py) before connecting. Windows Server sessions, including interactive comparisons, deploy a temporary worker through WinRM and add an inbound TCP 49328 rule scoped to the client address, server address and worker executable. Some direct Linux sessions also require temporary UFW changes for TCP 49327. Use these profiles only with permission for those changes.
- The helpers attempt cleanup when sessions end. After errors, interrupted connections or power loss, check the remote worker, listeners and firewall rules. Confirm restoration before another run. Do not turn off host verification or the firewall to get a connection.
- The installer is unsigned. The profile contains network identifiers and an account name. Model caches survive disconnects. Equilíbrio stores timing and technical identifiers for reuse for seven days. Keep these local. Do not share installation folders, raw logs, token IDs from private prompts or private profiles.

Please report reproducible security issues privately to the maintainer. Never post live credentials, invitations or data from real deployments to a public issue.
