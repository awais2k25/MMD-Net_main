# Agent Instructions

Read this entire file before starting any task.

## 1. The Instruction Hierarchy

To avoid context overload, instructions cascade from Global → Global Domain → Project → Local Domain.

* **Global Rules**: MUST read `/home/admin-cnae/Documents/gitRepos/MCP-Setup/rules/global_rules.md` (if it exists) for cross-project standards.
* **Global Domain Rules**: MUST read the relevant global domain file if applicable to the task:
  - Frontend: `/home/admin-cnae/Documents/gitRepos/MCP-Setup/rules/frontend/frontend_rules.md`
  - Backend: `/home/admin-cnae/Documents/gitRepos/MCP-Setup/rules/backend/backend_rules.md`
  - Database: `/home/admin-cnae/Documents/gitRepos/MCP-Setup/rules/database/database_rules.md`
  - ML/AI: `/home/admin-cnae/Documents/gitRepos/MCP-Setup/rules/machine_learning/ml_rules.md`
  - Websearch: `/home/admin-cnae/Documents/gitRepos/MCP-Setup/rules/websearch/websearch_rules.md`
* **Project Rules**: This current file serves as the project-specific root.
* **Local Domain Routing**: If your task touches specific domains in this project, MUST read:
  - Machine Learning: `.claude/rules/machine_learning/ml_rules.md`
  - Data Processing: `.claude/rules/data_processing/data_rules.md`

## 2. Self-Correcting Rules Engine

### Adding Rules
When the user corrects you, immediately append a new rule to the "Learned Rules" section at the bottom of this file.
Format: `N. [CATEGORY] Never/Always do X — because Y.`
Categories: `[STYLE]`, `[CODE]`, `[ARCH]`, `[TOOL]`, `[PROCESS]`, `[DATA]`, `[UX]`, `[SECURITY]`, `[OTHER]`

### Promoting Rules to Global
If you believe a newly learned rule is universally applicable across all projects (or a generic global domain):
- **DO NOT** add it to global rules silently.
- **MUST** ask the user with: evidence, pros, cons, and the exact rule definition.
- Only proceed if the user explicitly approves.
- After writing, auto-commit and push the MCP-Setup repo.

### Rule Consolidation Protocol
If the Learned Rules exceed 20 items, or you notice conflicting rules:
- **DO NOT** consolidate them silently.
- **MUST** present a plan to the user explaining the conflicts, pros/cons of each option, and await explicit approval before moving them to local `.claude/rules/<domain>/` files.

## 3. Continuous Improvement

- **Skill Distillation**: If we successfully resolve a complex, multi-step workflow, proactively suggest: *"Would you like me to use the workflow-skill-creator to package this into a reusable skill in `.claude/skills/`?"*
- **GitNexus Sync**: After major architectural changes, remind the user to run `npx gitnexus analyze` to keep the index stats below updated.

---

<!-- gitnexus:start -->
## GitNexus — Code Intelligence

This project is indexed by GitNexus as **MMD-Net_main_v2_7** (1427 symbols, 1940 relationships, 15 execution flows). Use the GitNexus MCP tools to understand code, assess impact, and navigate safely.

> If any GitNexus tool warns the index is stale, run `npx gitnexus analyze` in terminal first.

### Always Do

- **MUST run impact analysis before editing any symbol.** Before modifying a function, class, or method, run `gitnexus_impact({target: "symbolName", direction: "upstream", repo: "MMD-Net_main_v2_7"})` and report the blast radius (direct callers, affected processes, risk level) to the user.
- **MUST run `gitnexus_detect_changes()` before committing** to verify your changes only affect expected symbols and execution flows.
- **MUST warn the user** if impact analysis returns HIGH or CRITICAL risk before proceeding with edits.
- When exploring unfamiliar code, use `gitnexus_query({query: "concept", repo: "MMD-Net_main_v2_7"})` to find execution flows instead of grepping. It returns process-grouped results ranked by relevance.
- When you need full context on a specific symbol — callers, callees, which execution flows it participates in — use `gitnexus_context({name: "symbolName", repo: "MMD-Net_main_v2_7"})`.

### Never Do

- NEVER edit a function, class, or method without first running `gitnexus_impact` on it.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis.
- NEVER rename symbols with find-and-replace — use `gitnexus_rename` which understands the call graph.
- NEVER commit changes without running `gitnexus_detect_changes()` to check affected scope.

### GitNexus Resources

| Resource | Use for |
|----------|---------|
| `gitnexus://repo/MMD-Net_main_v2_7/context` | Codebase overview, check index freshness |
| `gitnexus://repo/MMD-Net_main_v2_7/clusters` | All functional areas |
| `gitnexus://repo/MMD-Net_main_v2_7/processes` | All execution flows |
| `gitnexus://repo/MMD-Net_main_v2_7/process/{name}` | Step-by-step execution trace |

### GitNexus & Architecture Skills — `.claude/skills/`

All GitNexus skills live in `.claude/skills/gitnexus/`. Read the relevant SKILL.md before using that workflow.

| Task | Skill File |
|------|-----------|
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus/gitnexus-cli/SKILL.md` |
| Architecture & Multi-Modal Knowledge Graph / `/graphify` | `.claude/skills/graphify/SKILL.md` |

> **Adding new skills?** Drop a folder under `.claude/skills/<skill-name>/SKILL.md` and add a row to the table above so all agents discover it automatically.
<!-- gitnexus:end -->

---

## 🗺️ Codebase Intelligence & Graph Engines: Graphify vs. GitNexus

This repository leverages two complementary knowledge graph layers for architectural understanding and safe refactoring:

### 1. Graphify (`graphifyy` / `/graphify`) — Macro Multi-Modal Asset Linking
- **Scope**: Macro-level architectural mapping across heterogeneous project assets.
- **Capabilities**: Connects documentation (thesis methodology, Markdown notes, test logs), research figures, dataset preprocessing scripts, and deepfake multimodal neural network models (audio, visual, disentanglement heads, TSNE visualizers) into a unified deterministic knowledge graph via `tree-sitter` AST parsing without external vector stores.
- **Primary Use Cases**:
  - Ingestion-time document, thesis methodology & paper structural indexing.
  - Cross-modal linking: tracing how thesis methodology concepts map to PyTorch model modules and loss functions.
  - Holistic architectural exploration across research documentation and deep learning code.

### 2. GitNexus (`gitnexus` / `/gitnexus-guide`) — Micro Symbol Call Graphs & Impact Analysis
- **Scope**: Micro-level symbol call graphs, process execution traces, and mutation blast radius.
- **Capabilities**: Parses AST symbols (functions, classes, methods, variables), analyzes call paths, builds program dependence graphs (PDG), and runs upstream/downstream impact analysis.
- **Primary Use Cases**:
  - Code refactoring and symbol renaming (`gitnexus_rename` / `rename`).
  - Pre-edit impact analysis (`gitnexus_impact({target, direction: "upstream", repo: "MMD-Net_main_v2_7"})`) and regression prevention.
  - Step-by-step execution flow debugging (`gitnexus://repo/MMD-Net_main_v2_7/process/{name}`).

### Complementary Coexistence Matrix

| Task / Objective | Recommended Engine | Workflow / Tool |
|---|:---:|---|
| **Blast radius & safe symbol refactoring** | **GitNexus** | `gitnexus_impact({target: "symbol", direction: "upstream", repo: "MMD-Net_main_v2_7"})` |
| **Step-by-step execution flow trace** | **GitNexus** | `gitnexus_query({query: "concept", repo: "MMD-Net_main_v2_7"})` / `gitnexus_context()` |
| **Connecting thesis methodology & papers to PyTorch modules** | **Graphify** | `graphify query "How does disentanglement loss link to models?"` |
| **Mapping dataset loaders to training/eval scripts** | **Graphify** | `graphify query --from "DataLoader" --to "TrainScript"` |
| **Ingestion-time multi-modal asset indexing** | **Graphify** | `graphify build --include "**/*.md" --include "models/**/*.py"` |

---

## Learned Rules

<!-- New rules are appended below this line. Do not edit above this section. -->
