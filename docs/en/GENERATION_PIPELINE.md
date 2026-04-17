# ACE-Step 1.5 Generation and Serving Pipeline

This document explains how inference requests move through the repository, from Gradio, FastAPI, or CLI input to generated audio files and metadata.

## Runtime Components

The generation stack has three layers:

1. Surface adapters: Gradio, FastAPI, and CLI.
2. Public orchestration: `acestep/inference.py`.
3. Execution engines: `LLMHandler` and `AceStepHandler`.

```mermaid
sequenceDiagram
    participant User as User / Caller
    participant Surface as Gradio / API / CLI
    participant Inference as acestep/inference.py
    participant LLM as LLMHandler
    participant DiT as AceStepHandler
    participant Files as Output files

    User->>Surface: Submit prompt, metadata, audio inputs
    Surface->>Inference: Build GenerationParams + GenerationConfig
    Inference->>Inference: Normalize seeds and requested batch
    alt LM reasoning enabled
        Inference->>LLM: Generate metadata and audio codes
        LLM-->>Inference: CoT metadata, caption/lang updates, audio codes
    end
    Inference->>DiT: generate_music(...)
    DiT->>DiT: Prepare conditioning and diffusion payload
    DiT->>DiT: Run service_generate diffusion path
    DiT->>DiT: Decode latents to waveform
    DiT-->>Inference: Audio tensors, metadata, timings
    Inference->>Files: Save audio and side outputs
    Inference-->>Surface: GenerationResult
```

## Entry Points into Inference

### Gradio

The Gradio app is created in `acestep/acestep_v15_pipeline.py` and `acestep/ui/gradio/interfaces/__init__.py`.

The primary generation button wiring lives in `acestep/ui/gradio/events/wiring/generation_run_wiring.py`:

- clear existing outputs
- call `generate_with_batch_management(...)`
- optionally queue background AutoGen batches

### FastAPI

The FastAPI service is started in `acestep/api_server.py`.

Main inference-related routes include:

- `POST /release_task`
- `POST /query_result`
- `POST /create_random_sample`
- `POST /format_input`
- `GET /v1/models`
- `GET /v1/audio`
- `POST /v1/lora/load`
- `POST /v1/lora/unload`
- `POST /v1/lora/toggle`
- `POST /v1/lora/scale`
- `GET /v1/lora/status`
- `POST /v1/reinitialize`

`/release_task` and `/query_result` form the async job-style API surface. The server keeps queue/job state in memory, which is why the module notes that it should be run with `workers=1`.

### CLI

`cli.py` uses the same handlers and the same `acestep/inference.py` abstractions, but exposes them through an interactive terminal workflow instead of a web surface.

## Public Inference Contract

`acestep/inference.py` is the most important file for understanding request shaping.

It defines:

- `GenerationParams`: user intent, conditioning audio, metadata, LM options, and DiT settings
- `GenerationConfig`: batch policy, seed policy, LM batch chunk size, output format
- `GenerationResult`: final audio outputs and metadata for callers
- `UnderstandResult`, `CreateSampleResult`, and `FormatSampleResult`: auxiliary LM-driven flows

In practice, `GenerationParams` answers "what music do we want" and `GenerationConfig` answers "how should the runtime execute it."

## LLM Stage

`LLMHandler` in `acestep/llm_inference.py` is responsible for the 5Hz language model.

Its main jobs are:

- initialize the LM backend (`vllm`, `pt`, or `mlx`)
- choose safe memory utilization for the current GPU tier
- run chunked LM generation for batch requests
- perform constrained decoding for metadata and audio-code generation
- unload and clean distributed state when needed

### When the LM is used

`acestep/inference.py:generate_music(...)` turns on LM usage when any of these are true:

- `thinking=True`
- `use_cot_caption=True`
- `use_cot_language=True`
- `use_cot_metas=True`

The LM is skipped for certain audio-driven edit tasks such as `cover` and `repaint`, where the request already depends primarily on source/reference audio.

### LM output shape

The LM can contribute:

- generated or completed music metadata
- rewritten caption and vocal language
- audio code sequences for DiT conditioning

That output is then merged back into the user-provided request rather than replacing all request fields unconditionally.

## DiT Stage

`AceStepHandler` in `acestep/handler.py` is the runtime facade over the DiT and VAE path.

The handler is intentionally composed from many mixins exported by `acestep/core/generation/handler/__init__.py`. This keeps the public class stable while moving individual responsibilities into focused modules.

### Handler decomposition

```mermaid
flowchart TD
    H["AceStepHandler"] --> INIT["InitServiceMixin<br/>startup and model loading"]
    H --> REQ["GenerateMusicRequestMixin<br/>request normalization"]
    H --> PAY["GenerateMusicPayloadMixin<br/>payload shaping"]
    H --> BATCH["BatchPrepMixin<br/>conditioning batch prep"]
    H --> COND["Conditioning* mixins<br/>text, masks, embeddings, targets"]
    H --> DIFF["DiffusionMixin<br/>diffusion execution"]
    H --> VAE["VaeEncode/VaeDecode* mixins<br/>audio latent conversion"]
    H --> IO["IoAudioMixin<br/>audio IO and save helpers"]
    H --> LORA["LoraManagerMixin + lora/*<br/>runtime adapter loading"]
    H --> META["MetadataMixin / Lyric* mixins<br/>metadata and timestamp helpers"]
    H --> SERVE["ServiceGenerate* mixins<br/>service-style orchestration"]
```

### Service-style generation flow

The high-level service path is implemented in `acestep/core/generation/handler/service_generate.py`.

That flow:

1. normalizes incoming captions, lyrics, metadata, and seeds
2. prepares a batch payload
3. preprocesses the batch into tensors and masks
4. resolves seed policy
5. builds generation kwargs
6. runs diffusion
7. attaches outputs, optionally including intermediate tensors

That orchestration is intentionally thin; most work is delegated to helper mixins.

## Request Lifecycle Inside `generate_music(...)`

```mermaid
flowchart TD
    A["GenerationParams + GenerationConfig"] --> B["Decide seed list and batch policy"]
    B --> C{"Need LM?"}
    C -- Yes --> D["LLMHandler.generate_with_stop_condition(...)"]
    D --> E["Merge CoT metadata and audio codes into request"]
    C -- No --> E
    E --> F["AceStepHandler.generate_music(...)"]
    F --> G["Conditioning prep + diffusion + VAE decode"]
    G --> H["AudioSaver / normalization / UUIDs"]
    H --> I["GenerationResult"]
```

Notable behavior in this phase:

- user-provided audio codes short-circuit LM audio-code generation
- metadata produced by the LM only fills missing fields
- repaint and cover tasks preserve the audio-driven request path
- output saving is centralized so different surfaces return the same result shape

## Gradio UI Architecture

The Gradio implementation is deliberately split three ways.

### 1. Interface construction

`acestep/ui/gradio/interfaces/*` builds components and layout sections:

- generation settings
- generation tab controls
- results panel
- training panel
- dataset explorer

### 2. Event helpers

`acestep/ui/gradio/events/*` contains logic for:

- generation validation and service init
- metadata loading and LM actions
- result scoring, batch navigation, and LRC handling
- training triggers and dataset operations

### 3. Wiring contracts

`acestep/ui/gradio/events/wiring/*` centralizes long ordered IO lists used by Gradio `.click(...).then(...)` chains.

This is important because the UI uses many positional component lists that would otherwise be fragile to maintain.

```mermaid
flowchart LR
    A["interfaces/*"] --> B["create_gradio_interface(...)"]
    C["events/*"] --> B
    D["events/wiring/*"] --> B
    B --> E["Generation tab"]
    B --> F["Training tab"]
    B --> G["Results tab state"]
```

## FastAPI Server Architecture

`acestep/api_server.py` is a large orchestration module that owns:

- request/response models
- generation job queueing
- model auto-download helpers
- health and stats endpoints
- LoRA runtime endpoints
- training route registration

Training-specific endpoints are further split under `acestep/api/*` and mounted through `register_training_api_routes(...)`.

## LoRA Runtime Integration

Runtime LoRA support spans two layers:

- `acestep/core/lora/*` contains registry building, adapter introspection, and scaling application
- `acestep/core/generation/handler/lora/*` contains handler-facing adapter lifecycle helpers

`LoraService` in `acestep/core/lora/service.py` provides a small stateful facade that can:

- discover adapter names
- build a registry of scale targets
- select an active adapter
- apply scale changes safely

This logic is surfaced through both Gradio and FastAPI.

## Model Variants and Backends

Model code is split under `acestep/models/`:

- `turbo/`
- `base/`
- `sft/`
- `mlx/`

The repository also vendors `acestep/third_parts/nano-vllm/` for LM serving.

At runtime, backend choice depends on platform and available VRAM:

- `vllm` or embedded `nano-vllm` for supported non-Apple LM inference
- `pt` for PyTorch LM fallback
- `mlx` for Apple Silicon native acceleration

`acestep/gpu_config.py` and startup code in `acestep/acestep_v15_pipeline.py` determine many of these defaults.

## Operational Notes

- The Gradio app does hardware-tier detection at startup and chooses sensible defaults for LM initialization, offload, quantization, and duration limits.
- The API server can auto-download missing checkpoints and select Hugging Face or ModelScope based on network reachability.
- Output saving, normalization, UUID generation, and LoRA hash tracking are centralized in `acestep/audio_utils.py`.

## Best Files to Read Before Changing Inference

Read these in order:

1. `acestep/inference.py`
2. `acestep/handler.py`
3. `acestep/core/generation/handler/service_generate.py`
4. `acestep/core/generation/handler/init_service*.py`
5. `acestep/llm_inference.py`
6. `acestep/ui/gradio/events/wiring/generation_run_wiring.py`
7. `acestep/api_server.py`

## Related Documents

- [Codebase Architecture](./CODEBASE_ARCHITECTURE.md)
- [Training and Data Pipeline](./TRAINING_PIPELINE.md)
