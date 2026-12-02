## What this changes

<!-- New or changed methods, and anything outside methods/ (categories, schema, tests). -->

- Methods:
- Other changes:

## Preview

<!-- Merge this branch into dev, deploy the development site, and link the pages:
     cd fhat-methods-site && npm run deploy:dev   (builds the latest dev)
     Methods that are new or changed relative to main are listed at https://dev.fhat.dev/drafts/ -->

## Review checklist (copy the block once per method)

### `<method-id>`

- [ ] **Page:** reads clearly on the development site; "when to use" and "when not to use" are accurate and point to the right alternatives.
- [ ] **Algorithm:** formulas, coefficients and conventions match the cited sources.
- [ ] **Sources:** every source has the right `role`, `short` and `year`; the origin is a real, checkable attribution (or there is none); DOIs open the right paper.
- [ ] **Libraries:** each `implementations` link opens the official documentation, the library really implements this method, and `same` / `variant` is right.
- [ ] **Evidence:** every verify script passes in the build, and the Evidence box says what it checks.
- [ ] **Checks:** `checks/check_port.py` passes on the reference, and `verify/check_cases.py` shows typical porting mistakes are caught.
- [ ] **Selection:** a few problems described to the development site's MCP server choose the method when it fits, and do not choose it when it does not.
- [ ] **Fresh agent (optional):** an agent that did not write the skill found, ported and checked it from the development site without help.
- [ ] **Ready:** the method passes this list. Methods that do not stay on their branch; there is no draft status, so merging into `main` publishes everything in the branch.

## Repository checks

- [ ] `npm run all` passes with 0 errors.
