# ACE-Step 1.5 Codebase Architecture

This document is a developer-oriented map of the repository. It complements the existing user guides by explaining how the code is organized, which entry points matter, and how the main inference and training flows move through the package.

## Scope

Use this document when you need to answer one of these questions:

- Where does a Gradio, CLI, or API request enter the system?
- Which packages own inference, training, UI wiring, and model definitions?
- How are the large handler and UI layers decomposed?
- Which files should you read before changing a feature?

For user-facing workflows, start with:

- [Installation](./INSTALL.md)
- [Gradio Guide](./GRADIO_GUIDE.md)
- [Inference Guide](./INFERENCE.md)
- [API Guide](./API.md)
- [CLI Guide](./CLI.md)
- [LoRA Training Tutorial](./LoRA_Training_Tutorial.md)

## Repository at a Glance

ACE-Step 1.5 is an open-source music generation system with four major runtime surfaces:

1. `uv run acestep` launches the Gradio application.
2. `uv run acestep-api` launches the FastAPI service.
3. `python cli.py` runs an interactive generation CLI.
4. `python train.py` runs the Side-Step training CLI and wizard.

At the package level, the repository separates orchestration from model code and from UI code:

```mermaid
flowchart TD
    subgraph EntryPoints["Entry Points"]
        EP1["acestep/acestep_v15_pipeline.py<br/>Gradio app"]
        EP2["acestep/api_server.py<br/>FastAPI server"]
        EP3["cli.py<br/>Interactive generation CLI"]
        EP4["train.py<br/>Training CLI + wizard"]
    end

    subgraph Runtime["Runtime Orchestration"]
        H["acestep/handler.py<br/>AceStepHandler"]
        L["acestep/llm_inference.py<br/>LLMHandler"]
        I["acestep/inference.py<br/>Public inference facade"]
        G["acestep/gpu_config.py<br/>Device / tier policy"]
        MD["acestep/model_downloader.py<br/>Checkpoint acquisition"]
    end

    subgraph UI["User Interfaces"]
        GUI["acestep/ui/gradio/*"]
        API["acestep/api/*"]
    end

    subgraph Core["Core Logic"]
        GEN["acestep/core/generation/handler/*<br/>Decomposed generation mixins"]
        LORA["acestep/core/lora/*"]
        SCORE["acestep/core/scoring/*"]
    end

    subgraph Models["Model Implementations"]
        MV["Shared model variant code"]
        M1["acestep/models/turbo/*"]
        M2["acestep/models/base/*"]
        M3["acestep/models/sft/*"]
        M4["acestep/models/mlx/*"]
        M5["acestep/third_parts/nano-vllm/*"]
    end

    subgraph Training["Training and Data"]
        T1["acestep/training/*"]
        T2["acestep/training_v2/*"]
        T3["acestep/training/dataset_builder_modules/*"]
    end

    EP1 --> GUI
    EP2 --> API
    EP3 --> I
    EP4 --> T2

    GUI --> I
    API --> I
    I --> H
    I --> L
    H --> GEN
    H --> LORA
    H --> SCORE
    H --> MV
    L --> M5
    L --> MV
    T2 --> T1
    T2 --> MV
```

## Major Packages

| Package | Responsibility | Notes |
| --- | --- | --- |
| `acestep/` | Top-level runtime entry points and shared helpers | Contains handlers, inference facade, GPU policy, downloader, and API/CLI launchers |
| `acestep/core/generation/handler/` | Decomposed generation implementation | This is the operational core behind `AceStepHandler`; it contains 80+ focused mixin modules |
| `acestep/core/lora/` | LoRA registry, introspection, and scaling helpers | Used by runtime adapter loading and scale control |
| `acestep/core/scoring/` | Audio scoring and alignment utilities | Used for result evaluation and quality scoring |
| `acestep/models/` | Variant-specific DiT model implementations | `turbo`, `base`, `sft`, and `mlx` backends live here |
| `acestep/ui/gradio/` | Web UI composition, events, and i18n | The Gradio UI is heavily decomposed into interfaces, event helpers, and wiring modules |
| `acestep/api/` | Training and dataset API route modules | FastAPI training endpoints are split out of the main server |
| `acestep/training/` | Shared training/data primitives | Includes the data module, dataset builder facade, and shared LoRA utilities |
| `acestep/training_v2/` | Side-Step training system | CLI, wizard, preprocess pipeline, trainer variants, presets, and console UI |
| `acestep/third_parts/nano-vllm/` | Embedded lightweight vLLM-style backend | Used for LM inference on supported platforms |

## Entry Points

| Entry point | Script name | What it does |
| --- | --- | --- |
| `acestep/acestep_v15_pipeline.py` | `acestep` | Detects hardware tier, prepares service defaults, instantiates handlers, and builds the Gradio UI |
| `acestep/api_server.py` | `acestep-api` | Boots FastAPI, owns async generation job management, exposes model and LoRA endpoints, and mounts training routes |
| `cli.py` | direct Python invocation | Interactive generation CLI on top of the same handler and inference abstractions |
| `train.py` | direct Python invocation | Side-Step training CLI with subcommands and an interactive wizard |
| `acestep/model_downloader.py` | `acestep-download` | Downloads checkpoints and syncs local model code into checkpoint directories |

## Request Paths

### Inference surfaces

```mermaid
flowchart LR
    A["Gradio UI"] --> I["acestep/inference.py"]
    B["FastAPI generation endpoints"] --> I
    C["cli.py"] --> I
    I --> L["LLMHandler"]
    I --> H["AceStepHandler"]
    H --> O["Audio files + metadata + scores + LRC"]
```

### Training surfaces

```mermaid
flowchart LR
    A["train.py subcommands"] --> B["training_v2/cli/*"]
    C["train.py wizard"] --> D["training_v2/ui/*"]
    E["FastAPI training routes"] --> F["acestep/api/train_api_*"]
    B --> G["training_v2/preprocess.py"]
    B --> H["training_v2/trainer_fixed.py / trainer_vanilla.py"]
    D --> B
    F --> G
    F --> H
```

## Design Patterns Used in This Repository

### 1. Facade plus decomposition modules

Several public modules are intentionally thin facades that preserve stable import paths while delegating implementation to smaller files:

- `acestep/handler.py` exposes `AceStepHandler` but most logic lives in `acestep/core/generation/handler/*`.
- `acestep/ui/gradio/events/generation_handlers.py` re-exports focused generation event helpers.
- `acestep/ui/gradio/events/results_handlers.py` re-exports result and batch-management helpers.
- `acestep/training/dataset_builder.py` re-exports the smaller dataset builder modules.
- `acestep/training_v2/cli/common.py` preserves old imports while routing to `args.py`, `validation.py`, and `config_builder.py`.

This is consistent with the repository guidance to reduce risk by splitting large mixed-responsibility modules.

### 2. Handler-oriented orchestration

Two runtime objects dominate the generation stack:

- `AceStepHandler` owns DiT, VAE, conditioning, decoding, LoRA integration, and service-style generation orchestration.
- `LLMHandler` owns the 5Hz language model, constrained decoding, chunked LM inference, and metadata/code generation.

The public `generate_music(...)` function in `acestep/inference.py` coordinates both handlers rather than exposing model internals directly.

### 3. IO wiring isolation in the Gradio UI

The Gradio code intentionally separates:

- component creation in `acestep/ui/gradio/interfaces/*`
- event logic in `acestep/ui/gradio/events/*`
- long ordered input/output contracts in `acestep/ui/gradio/events/wiring/*`

That separation matters because the UI has many click/then chains with long positional argument lists.

## Reading Order for New Contributors

If you are trying to understand the repository quickly, this order is the most efficient:

1. Read `README.md` for the supported product surfaces.
2. Read `acestep/acestep_v15_pipeline.py`, `acestep/api_server.py`, `cli.py`, and `train.py`.
3. Read `acestep/inference.py` to see the public inference contract.
4. Read `acestep/handler.py` and `acestep/core/generation/handler/__init__.py`.
5. Read the matching subsystem guide:
   - [Generation and Serving Pipeline](./GENERATION_PIPELINE.md)
   - [Training and Data Pipeline](./TRAINING_PIPELINE.md)

## Package Hotspots

These areas account for most of the architectural complexity:

- `acestep/core/generation/handler/`: decomposed execution path for service init, conditioning, diffusion, VAE encode/decode, and output packaging.
- `acestep/ui/gradio/events/`: high-volume UI state transitions and streaming generation/training events.
- `acestep/training_v2/`: Side-Step CLI, preprocessing, presets, and trainer orchestration.
- `acestep/api_server.py`: broad server entry point that mixes request models, async job management, health endpoints, LoRA endpoints, and startup logic.

## Where to Change Things

| Goal | Start here |
| --- | --- |
| Change generation parameters or defaults | `acestep/inference.py`, `acestep/ui/gradio/interfaces/generation_*`, `cli.py` |
| Change model/device initialization | `acestep/core/generation/handler/init_service*.py`, `acestep/gpu_config.py`, `acestep/llm_inference.py` |
| Change LoRA runtime behavior | `acestep/core/lora/*`, `acestep/core/generation/handler/lora/*`, FastAPI LoRA routes in `acestep/api_server.py` |
| Change Gradio wiring | `acestep/ui/gradio/interfaces/*`, `acestep/ui/gradio/events/*`, `acestep/ui/gradio/events/wiring/*` |
| Change training CLI or wizard flows | `train.py`, `acestep/training_v2/cli/*`, `acestep/training_v2/ui/*` |
| Change preprocessing or tensor dataset shape | `acestep/training_v2/preprocess*.py`, `acestep/training/data_module.py`, `acestep/training/dataset_builder_modules/*` |
| Change FastAPI dataset/training endpoints | `acestep/api/*`, `acestep/api_server.py` |

## Related Documents

- [Generation and Serving Pipeline](./GENERATION_PIPELINE.md)
- [Training and Data Pipeline](./TRAINING_PIPELINE.md)
