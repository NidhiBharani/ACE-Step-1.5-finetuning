# ACE-Step 1.5 Training and Data Pipeline

This document explains the Side-Step training stack embedded in the repository: preprocessing, tensor datasets, adapter training, the interactive wizard, and the FastAPI training endpoints.

## Training Stack Overview

ACE-Step ships two training layers:

- `acestep/training/`: shared data and adapter utilities
- `acestep/training_v2/`: the Side-Step training system and user flows

The main entry point is `train.py`.

```mermaid
flowchart TD
    A["train.py"] --> B{"Mode"}
    B --> C["Subcommand CLI"]
    B --> D["Interactive wizard"]
    C --> E["training_v2/cli/*"]
    D --> F["training_v2/ui/*"]
    E --> G["preprocess.py"]
    E --> H["trainer_fixed.py / trainer_vanilla.py"]
    E --> I["estimate.py"]
    F --> E
    G --> J["Preprocessed .pt dataset"]
    J --> K["training/data_module.py"]
    K --> H
```

## Modes Exposed by `train.py`

`train.py` supports three subcommands:

- `vanilla`: reproduces the older training behavior
- `fixed`: uses the corrected training path and is the recommended mode
- `estimate`: runs gradient sensitivity analysis without training

If `train.py` is invoked without a subcommand, it launches the interactive wizard defined in `acestep/training_v2/ui/wizard.py`.

## Wizard and CLI Structure

The training CLI is intentionally decomposed:

- `training_v2/cli/args.py`: argument parser construction
- `training_v2/cli/validation.py`: path validation and target-module resolution
- `training_v2/cli/config_builder.py`: config object construction
- `training_v2/cli/train_fixed.py`: fixed-mode execution
- `training_v2/cli/train_vanilla.py`: vanilla-mode execution

The wizard side is also decomposed:

- `training_v2/ui/wizard.py`: session loop
- `training_v2/ui/wizard_menus.py`: menu definitions
- `training_v2/ui/flows*.py`: flow builders for preprocess, estimate, and training
- `training_v2/ui/presets.py`: preset handling
- `training_v2/settings.py`: persisted local settings

This keeps the top-level `train.py` file as a dispatcher rather than a monolithic controller.

## Preprocessing Pipeline

The most important training prerequisite is the preprocessing pipeline in `acestep/training_v2/preprocess.py`.

It converts raw audio into precomputed `.pt` tensor files suitable for training without repeatedly running VAE and text encoding during every training step.

### Why preprocessing exists

The repository chooses a preprocessed tensor dataset because it reduces runtime training cost and VRAM pressure. The training loop can then focus on the DiT adapter updates instead of recomputing VAE and text-encoder outputs.

### Two-pass design

The preprocessor uses sequential model loading to minimize peak memory use:

```mermaid
flowchart LR
    A["Audio files + optional dataset JSON"] --> B["Discovery and metadata load"]
    B --> C["Pass 1: VAE + text encoder"]
    C --> D["Intermediate .tmp.pt files"]
    D --> E["Pass 2: DiT encoder"]
    E --> F["Final .pt tensor dataset + manifest"]
```

Pass 1 is the lighter stage:

- discover audio files
- load dataset-level and sample-level metadata
- load audio
- VAE-encode target audio
- text-encode prompt and lyrics
- save intermediate tensors

Pass 2 is the heavier stage:

- load the DiT-side encoder path
- build final context latents and final tensor payloads
- write the training-ready `.pt` samples

### Metadata input modes

The preprocessor supports two input modes:

- `--dataset-json`: a rich metadata file with sample attributes and audio locations
- `--audio-dir`: recursive scan of an audio directory with simpler defaults

The JSON mode supports richer prompt shaping, including dataset-level metadata such as `custom_tag`, `tag_position`, and `genre_ratio`.

## Tensor Dataset Format

The training loop consumes `.pt` files via `PreprocessedTensorDataset` in `acestep/training/data_module.py`.

Each sample contains precomputed tensors such as:

- `target_latents`
- `attention_mask`
- `encoder_hidden_states`
- `encoder_attention_mask`
- `context_latents`
- `metadata`

`collate_preprocessed_batch(...)` pads variable-length tensors to the longest sample in the batch and returns a dense batch dictionary.

### Why this matters

This design lets training avoid repeated:

- audio decoding
- VAE encoding
- text encoding

That is one of the main differences between the preprocessing stage and the actual adapter training stage.

## Trainer Architecture

The corrected training path is orchestrated by `FixedLoRATrainer` in `acestep/training_v2/trainer_fixed.py`.

Its responsibilities are:

- validate the dataset directory
- seed the run
- instantiate the training module
- build the `PreprocessedDataModule`
- choose Fabric or fallback execution
- stream status updates back to the caller

The file is explicitly positioned as an orchestrator. Most step-level or persistence-heavy work is delegated to other modules.

### Trainer decomposition

```mermaid
flowchart TD
    A["FixedLoRATrainer"] --> B["fixed_lora_module.py<br/>step-level training logic"]
    A --> C["trainer_helpers.py<br/>checkpointing, resume, save, verify"]
    A --> D["trainer_basic_loop.py<br/>non-Fabric fallback"]
    A --> E["optim.py<br/>optimizer and scheduler builders"]
    A --> F["training/data_module.py<br/>tensor dataloader"]
    A --> G["tensorboard_utils.py<br/>logging"]
```

### Fabric vs fallback

If Lightning Fabric is available, the trainer uses it for:

- mixed precision
- device launch
- gradient-scaling-friendly setup

If Fabric is unavailable, training falls back to the basic PyTorch loop in `trainer_basic_loop.py`.

## Adapter Types

The training system supports both:

- LoRA via PEFT
- LoKR via LyCORIS

The corrected trainer is adapter-type aware, but the dataset format is adapter-agnostic. The distinction mainly affects how trainable weights are injected into the model, not how sample tensors are prepared.

## Fixed vs Vanilla Training

The repository keeps both modes for compatibility:

- `fixed`: recommended corrected path
  - continuous timestep handling
  - corrected CFG dropout behavior
- `vanilla`: compatibility path for reproducing prior behavior

This split is intentional and should be preserved when documenting behavior or debugging regressions.

## Estimation Mode

`acestep/training_v2/estimate.py` provides a non-training mode for gradient sensitivity analysis.

This is useful when the user wants to inspect likely target modules or parameter sensitivity without running a full training job.

## Gradio Training Flow

The Gradio training tab is created in `acestep/ui/gradio/interfaces/training.py` and wired in `acestep/ui/gradio/events/wiring/training_run_wiring.py`.

That flow supports:

- loading a tensor dataset
- starting LoRA training
- stopping training
- exporting the trained adapter
- separate LoKR wiring through `training_lokr_wiring.py`

```mermaid
sequenceDiagram
    participant UI as Gradio training tab
    participant Wire as training_run_wiring.py
    participant Handlers as training_handlers.py
    participant Trainer as training_v2/*

    UI->>Wire: Click start training
    Wire->>Handlers: start_training(...)
    Handlers->>Trainer: Build configs and run trainer
    Trainer-->>Handlers: Stream progress updates
    Handlers-->>UI: Progress text, logs, loss plot, state
```

## FastAPI Training and Dataset Endpoints

Training routes are registered through `acestep/api/train_api_service.py`, with additional dataset routes in `acestep/api/train_api_dataset_service.py`.

Key route groups include:

- training lifecycle
  - `POST /v1/training/start`
  - `POST /v1/training/start_lokr`
  - `POST /v1/training/stop`
  - `GET /v1/training/status`
  - `POST /v1/training/export`
- dataset management
  - `POST /v1/dataset/scan`
  - `POST /v1/dataset/load`
  - `POST /v1/dataset/auto_label`
  - `POST /v1/dataset/preprocess`
  - `GET /v1/dataset/samples`
  - `PUT /v1/dataset/sample/{sample_idx}`

These endpoints let a remote client drive much of the same workflow exposed through the local training UI.

## Dataset Builder Layer

`acestep/training/dataset_builder.py` is a thin public facade over `acestep/training/dataset_builder_modules/*`.

That lower-level module set handles responsibilities such as:

- audio IO
- scanning and manifest generation
- metadata and CSV handling
- text and lyric preprocessing
- VAE preprocessing
- dataset serialization and updates
- sample labeling

This layer is important when you need to work on dataset preparation rather than pure tensor preprocessing.

## Operational Considerations

- Windows uses special handling around worker counts because multiprocessing semantics differ from Unix-like systems.
- Path safety checks in `acestep/training/path_safety.py` are part of the training data loading path.
- The training system writes checkpoints, final adapter exports, and TensorBoard logs under the configured output directories.
- The wizard is meant to keep users inside one long-lived training session loop rather than making them restart `train.py` after each step.

## Best Files to Read Before Changing Training

Read these in order:

1. `train.py`
2. `acestep/training_v2/cli/args.py`
3. `acestep/training_v2/preprocess.py`
4. `acestep/training/data_module.py`
5. `acestep/training_v2/trainer_fixed.py`
6. `acestep/training_v2/fixed_lora_module.py`
7. `acestep/training_v2/ui/wizard.py`
8. `acestep/api/train_api_service.py`

## Related Documents

- [Codebase Architecture](./CODEBASE_ARCHITECTURE.md)
- [Generation and Serving Pipeline](./GENERATION_PIPELINE.md)
