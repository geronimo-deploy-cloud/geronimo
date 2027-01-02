---
name: deploy-model-spa
description: Scaffold, validate, and publish a static Vite single-page application to Cloudflare R2 via Geronimo Cloud.
---

# Deploy Model SPA

Use this skill to build and publish a static `spa` frontend backed by an HTTP model API.

## Checklist

1. **Scaffold the workload:**
   ```bash
   geronimo init spa <name>
   ```

2. **Configure `geronimo.yaml` (v2):**
   - Set `schema_version: "2"`, `type: spa`, `build_command: npm run build`, `build_dir: dist`, and `api_url_env_var: VITE_API_URL`.
   - `build_dir` must be a relative path with no `..` segments.
   - Never embed API keys (including `gdc_` keys) or secrets in frontend bundles or `env:`.

3. **Bind the API URL via `VITE_API_URL`:**
   - Read the backend URL from `import.meta.env.VITE_API_URL || ""`.
   - Do not hardcode `http://localhost`, `http://127.0.0.1`, or `ws://localhost` URLs anywhere in source files or built assets.
   - Develop locally with `geronimo dev -p <dir>` and run tests with `npm test` (if configured).

4. **Document the workload in OKF (`knowledge/overview.md`):**
   - Keep valid `---` YAML frontmatter with `type: workload-overview`.
   - Document `VITE_API_URL`, build output (`dist/index.html`), and deployment assumptions; ensure all relative links resolve.
   - After deployment, query docs with `cloud.list_knowledge` and `cloud.read_knowledge`.

5. **Install dependencies and run static validation:**
   ```bash
   npm --prefix <dir> install
   geronimo validate --format json -p <dir>
   ```
   Freshly scaffolded `spa` templates do not include `node_modules/`, so `npm install` must run inside `<dir>` before validation (otherwise `npm run build` fails with `vite: command not found`). The SPA sensor runs `build_command`, verifies `dist/index.html` exists, and scans built `.js` and `.html` files for hardcoded `localhost`/`127.0.0.1` URLs. Fix every violation until `status` is `"passed"` and copy the emitted `validation_hash`.

6. **Ensure cloud auth:**
   Authenticate with a `gdc_` API key via `GERONIMO_API_KEY` or `geronimo auth login`.

7. **Deploy static bundle preview to Cloudflare R2:**
   - Call `cloud.deploy_preview(validation_hash=<hash>, path=<dir>, version="0.1.0")`.
   - For `spa` manifests, this zips `build_dir` (`dist/`) and posts to `POST /v1/workloads/spa` for Cloudflare R2 static hosting.
   - Verify deployment status via `cloud.get_status(workload_id=<id>)` (find `<id>` with `cloud.list_workloads`).

8. **Promote to production (HITL):**
   - Call `cloud.deploy_prod(workload_id=<id>)`.
   - If the response returns HTTP `202` (`approval_required: true`), pause for human approval and re-invoke `cloud.deploy_prod(workload_id=<id>, approval_id=<approval_id>)`.
