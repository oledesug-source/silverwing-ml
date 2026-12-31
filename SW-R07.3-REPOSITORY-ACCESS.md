# SW-R07.3 repository access — blocked after access-restoration recheck

## Status

**Repository access failed again after the owner reported a grant. SW-R07.3 remains blocked before Diah implementation recovery or model execution.** The target is exactly `ndichiv-spec/Diah`; no unrelated repository was substituted or searched after this failure.

Initially generated: 2026-12-30T21:07:20Z
Reverified: 2026-12-31T09:46:47Z
Authentication reconciliation: 2026-12-31T10:07:26Z
Parent evidence: SW-R07.2 remains preserved.

## Read-only access checks

| Check | Result |
|---|---|
| Existing Git remotes | The Silverwing checkout has only `origin` pointing to `https://github.com/oledesug-source/silverwing-ml.git`; no Diah remote was present. |
| Authenticated GitHub connection | `gh auth status` exited 0. GitHub CLI reported login as `oledesug-source` using configured credentials; the token was redacted and not displayed. |
| Authenticated account API | `gh api user` succeeded for account `oledesug-source` (ID `274036529`). |
| Exact repository API | `gh api repos/ndichiv-spec/Diah` exited 1 with HTTP **404**, response message `Not Found`. |
| Exact repository Git access | `git ls-remote --heads https://github.com/ndichiv-spec/Diah.git` exited **128** with `remote: Repository not found.` and `fatal: repository ... not found`. |
| Repository visibility | **Unknown.** A 404 can indicate nonexistence or insufficient authorization; it does not prove that Diah does not exist. |

No credentials were printed, exposed, or requested. No Diah production files or existing pull requests were changed.

## Reverification after the owner reported access restoration

The following additional read-only checks were performed at 2026-12-31T09:46:47Z:

| Check | Result |
|---|---|
| Exact repository API again | `gh api repos/ndichiv-spec/Diah` again returned HTTP **404 Not Found**. |
| Exact repository Git access again | `git ls-remote --heads https://github.com/ndichiv-spec/Diah.git` exited **128** with `remote: Write access to repository not granted.` and HTTP **403**. |
| Authenticated account | `gh api user` still returned `oledesug-source` (ID `274036529`). |
| Pending repository invitations | `gh api user/repository_invitations` exited 0 and returned `[]`; no pending invitation was visible to this account. |
| Exact collaborator permission | `gh api repos/ndichiv-spec/Diah/collaborators/oledesug-source/permission` returned HTTP **404 Not Found**, so the permission status could not be retrieved. |
| OAuth scope headers | `gh api -i user` returned empty `X-Oauth-Scopes` and `X-Accepted-Oauth-Scopes` headers. This does not describe or exclude fine-grained repository permissions. |

The owner grant is treated as already granted. The remaining failure is in the active authentication session: both token environment variables contain the same `oledesug-source` token, but the exact repository response reports an empty OAuth scope set and requires `repo`. No further owner invitation or permission-setting request is needed.

## Consequences of the access failure

The following were not inspected or established: `docker-compose.yml`, the Ollama service and `ollama-model-init`, model initialization scripts, persistent volumes, Qwen configuration, backend provider integration, inference API, conversation/context management, model health checks, existing model storage, model inventory/digest, architecture, quantization, runtime version, endpoint availability, or actual inference.

Accordingly, no model recovery, model identity, inference, intelligence evaluation, tool-use, or Silverwing integration result is claimed. The other SW-R07.3 deliverables were not created because their required evidence is unavailable. No Ollama endpoint was invented, no duplicate model was downloaded, and no training experiment was started.

## Authentication session required

`gh auth setup-git` completed successfully. Git now has a GitHub-specific credential helper using `/usr/bin/gh auth git-credential`; no conflicting credential helper or HTTP authorization header was found. However, the three required checks still fail after that configuration:

- `gh api repos/ndichiv-spec/Diah` → HTTP **404 Not Found**.
- `gh repo view ndichiv-spec/Diah` → GraphQL could not resolve the repository.
- `git ls-remote --heads https://github.com/ndichiv-spec/Diah.git` → HTTP **403**, `Write access to repository not granted`.

`GH_TOKEN` and `GITHUB_TOKEN` are identical and both authenticate as `oledesug-source`; there is no CLI-versus-environment account mismatch. The exact repository response has an empty `X-Oauth-Scopes` value and `X-Accepted-Oauth-Scopes: repo`. The Arena GitHub connector lookup is unsupported.

The session requiring reconnection is the **Arena GitHub connection supplying `GH_TOKEN` and `GITHUB_TOKEN` for `oledesug-source`**. Please reconnect or refresh that Arena GitHub session with repository read permission. Do not request another repository invitation or owner permission grant, and do not provide tokens in chat.

After that session is refreshed, the next step is to inspect the exact Diah checkout read-only and distinguish historical implementation from currently available infrastructure before any model recovery or integration work.
