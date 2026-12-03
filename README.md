# `SECRET_ENGINE.md` — Especificação de Arquitetura (v0.1)

## 1. Visão Geral e Motivação Técnica

O **Secret Engine** é um motor de inferência de alta performance escrito em **Rust** com kernels **CUDA nativos (`sm_80` e `sm_86`)**, projetado para eliminar os gargalos estruturais do `llama.cpp` e o overhead de CPU/Python do `vLLM` ao executar modelos híbridos esparsos em hardware **NVIDIA Ampere** local.

### Problemas Resolvidos pelo Secret Engine

1. **Decode Esparso Real (QSA Top-2048):** Executa o *Lightning Indexer* e o kernel *FlashQSA* para ler apenas os **512 micro-blocos (2.048 tokens)** selecionados nas camadas de atenção, mantendo a latência de geração constante ($O(1)$) de 0% a 100% da janela de **256k tokens** (eliminando a queda de 50 tk/s para 13 tk/s).
2. **CUDA Graphs Ininterruptos com PLE/Engram:** Substitui a sincronização síncrona CPU↔GPU por *polling* de memória mapeada na GPU (`cuStreamWaitValue32` via UVA), permitindo que o grafo de execução da rede dispare em uma única chamada mesmo quando a tabela N-gram/PLE reside na RAM/NVMe do host.
3. **Execução Heterogênea Ampere com Paralelismo Configurável:** Suporta escalonamento assimétrico entre uma **CMP 170HX desbloqueada (`sm_80`, 64–80 GB HBM2e)** e **uma ou duas RTX 3090 (`sm_86`, 24 GB GDDR6X cada)** com seleção explícita entre divisão por **Camadas (`layer`)**, **Experts Proporcionais por Camada (`expert`)** ou **Tensor (`tensor`)**, incluindo rebalanceamento assíncrono guiado por limiares de carga individuais por GPU.
4. **Decodificação Especulativa (MTP) Amortizada sobre PCIe:** Verifica lotes de `K + 1` tokens em uma única passada distribuída com *checkpoint/rollback* determinístico do KV Cache e dos estados recorrentes do *Gated DeltaNet*, diluindo a latência de barramento PCIe 3.0 x4 e mantendo vazão acima de **150+ tk/s** por agente.
5. **Zero Overhead de Host:** Controle de requisições, gerenciamento de blocos de KV Cache (*PagedAttention*), balanceamento de *experts*, *sampling* e decodificação estruturada por gramática em **Rust puro**, crucial para extrair máxima vazão nos processadores **Xeon E5-2680 v2**.

---

## 2. Decisões de Precisão e Formato de Modelo

Para extrair o máximo dos Tensor Cores **BF16/FP16 (`HMMA`)** e da largura de banda HBM2e/GDDR6X das placas Ampere, o formato `UD-IQ3_XXS` (GGUF) deve ser substituído na conversão para o formato nativo do motor (`.sengine` / Safetensors alinhado).

### Por que abandonar `UD-IQ3_XXS` e `W8A8` na Ampere?

* **`UD-IQ3_XXS` (Descartado):** Usa *codebooks* não-lineares de 3 bits (`iq3xxs_grid`) que exigem desempacotamento escalar nas unidades ALU/INT antes de multiplicar, subutilizando os Tensor Cores FP16/BF16 da Ampere.
* **`W8A8` (Descartado):** Dobra o consumo de VRAM (~125+ GB apenas para os pesos do backbone completo) e depende dos Tensor Cores `IMMA` (INT8), que entregam menor eficiência relativa na CMP 170HX em comparação ao caminho FP16/BF16.

### Formato Escolhido: `W4A16 (Marlin Tile Layout)` + `KV Cache Q8_0/INT8 -> BF16`

| Componente | Precisão / Layout | Justificativa Técnica na Arquitetura Ampere (`sm_80` / `sm_86`) |
| --- | --- | --- |
| **MoE Experts (`mlp.experts`)** | **W4A16** (`group_size=128`, layout Marlin `16x64`) | Descompactação direta em registradores para `BF16` alimentando `mma.sync.aligned.m16n8k16`. Reduz a leitura de HBM2e em ~75% sem perda de acurácia. |
| **Atenção (`qkv`, `o_proj`) & GDN** | **W4A16** (`group_size=128`) ou **BF16** | Matrizes de projeção densas executam via *GEMV/GEMM* fundido em Tensor Cores `BF16`. |
| **Camadas Sensíveis** (`embed`, `lm_head`, `shared_expert`, `gate`, `QSA indexer`) | **BF16** (16 bits nativo) | Preserva 100% da precisão de roteamento Top-10 e seleção dos 512 blocos esparsos do QSA com custo mínimo de VRAM (~3,5 GB). |
| **KV Cache (12–16 camadas QSA)** | **INT8 Simétrico por Micro-Bloco** (`block_size=4`, escala `FP16`) | Ocupa **~34 KiB/token** (~8,9 GB em 256k tokens). No *decode*, apenas 2.048 tokens são lidos e convertidos `INT8 → BF16` em registradores para cálculo nos Tensor Cores `BF16`. |
| **Estado Gated DeltaNet (36–48 camadas)** | **BF16 / FP32** (Estado recorrente fixo) | Ocupa **~72 MB fixos** na VRAM, independente do tamanho do contexto, com suporte a *snapshot/rollback* para verificação especulativa MTP. |
| **MTP Draft Head (4B params)** | **W4A16** (`group_size=32`) ou **BF16** | ~2,2 GB em `W4A16-G32` (mantendo ~98% da taxa de aceitação especulativa) ou ~8,0 GB em `BF16` quando rodando no pool multi-GPU de 128 GB. |
| **Tabela Engram / PLE** | **INT4 / Q4_0** (~28,8 GB) | Em GPU única, fica pré-carregada na RAM do host via `mmap` + UVA. No pool Multi-GPU (112–128 GB), reside 100% na VRAM. |

---

## 3. Arquitetura de Software (Workspace Rust + CUDA)

O projeto é estruturado como um **Cargo Workspace** modular, separando o plano de controle assíncrono (`tokio`) da camada de despacho de hardware (`FFI C++/CUDA`).

```text
secret-engine/
├── Cargo.toml
├── engine.toml                   # Configuração de topologia Multi-GPU, split_mode, limiares por GPU e MTP
├── crates/
│   ├── engine-core/              # Grafo do modelo Qwen3.8-FN, agendador, PagedKV, QSA e Expert Balancer
│   │   └── src/
│   │       ├── config.rs         # SplitMode (Layer/Expert/Tensor), HardwareConfig, ExpertRebalanceConfig, MtpConfig
│   │       ├── expert_balancer.rs# Alocação proporcional por camada, EMA por GPU e planejamento de swap 1:1
│   │       ├── kv_cache.rs       # PagedAttention INT8 com truncate/rollback para MTP
│   │       ├── model.rs          # Forward batched (K+1 MTP), checkpoint DeltaNet e barreira pós-commit
│   │       ├── sampler.rs        # Sampling determinístico/estocástico e verificação especulativa
│   │       └── scheduler.rs      # Agendador contínuo multi-agente
│   ├── engine-cuda/              # Bindings Rust + Kernels CUDA (.cu) compilados via build.rs (sm_80, sm_86)
│   │   ├── build.rs              # Compilação dual-arch: -gencode arch=compute_80,code=sm_80 + compute_86,code=sm_86
│   │   ├── src/
│   │   │   └── lib.rs            # MultiGpuContext, descoberta NVLink/P2P, streams de compute/P2P/rebalance
│   │   └── kernels/
│   │       ├── common.cuh        # Primitivas Ampere HMMA, reduções warp e helpers FP16/BF16
│   │       ├── marlin_moe.cu     # Fused Top-10 Router + W4A16 Grouped GEMM com filtro expert_to_slot por GPU
│   │       ├── gated_deltanet.cu # Kernel recorrente de estado fixo (chunked prefill, batch MTP e rollback)
│   │       ├── flash_qsa.cu      # Lightning Indexer Top-512 + Attention Esparsa com KV INT8->BF16
│   │       ├── ple_uva_bridge.cu # Lookup N-gram assíncrono com cuStreamWaitValue32 (zero CUDA Graph break)
│   │       ├── linear_ops.cu     # GEMV/GEMM W4A16 e reduções parciais P2P/NVLink
│   │       └── rope_yarn.cu      # RoPE / YaRN para janelas até 256k tokens
│   ├── engine-distributed/       # Orquestração Multi-GPU (domínios NVLink + fronteira PCIe 3.0 x4)
│   ├── engine-grammar/           # Constrained decoding (JSON Schema / Regex) via llguidance (< 50 µs/token)
│   ├── engine-server/            # API HTTP/SSE compatível com vLLM/OpenAI + bridge Valkey/UDS para Secret Agency
│   └── secret-convert/           # CLI de conversão offline (Safetensors BF16/AWQ ou GGUF -> .sengine Marlin)
└── tests/                        # Benchmarks de perplexidade, latência multi-GPU (2k..256k) e fuzzing

```

### 3.1 Paralelismo Híbrido Selecionável (`Layer` / `Expert` / `Tensor`) e Balanceamento por GPU

O motor permite alternar via `engine.toml` (`split_mode`) entre três estratégias de particionamento conforme o perfil de carga (latência de agente único vs. vazão de múltiplos agentes paralelos):

1. **Divisão por Camadas (`split_mode = "layer"`):** Particiona blocos sequenciais de camadas proporcionalmente à VRAM de cada placa. Realiza **apenas 1 transferência PCIe por fronteira entre domínios**, maximizando a velocidade em `batch = 1` quando o barramento está restrito a PCIe 3.0 x4.
2. **Divisão Proporcional de Experts por Camada (`split_mode = "expert"` — Padrão Multi-GPU):**
* **Alocação Proporcional na VRAM:** Cada GPU hospeda uma fração de *slots* de *experts* de **todas as camadas MoE** proporcional à sua capacidade (`gpu_ratios`, ex.: `72% / 28%` para `170HX + 3090`, ou `57% / 21,5% / 21,5%` para `170HX + 2x 3090`), mantendo 100% dos *experts* residentes em VRAM.
* **Despacho Local sem Cópia de Pesos (`expert_to_slot`):** Em `marlin_moe.cu`, cada placa recebe sua tabela de mapeamento local (`expert_id -> slot >= 0` ou `-1` se remoto). Cada GPU calcula apenas os *experts* residentes na sua própria VRAM e emite somas parciais (`partial_out`).
* **Redução Hierárquica NVLink + PCIe:** Quando há **2x RTX 3090 unidas por ponte NVLink**, o `MultiGpuContext` detecta automaticamente o suporte a atômicos P2P nativos (`CUDA_DEV_P2P_ATTR_NATIVE_ATOMIC_SUPPORTED`) e agrupa as duas 3090 em um único domínio lógico: elas somam seus parciais via NVLink (~2 µs de latência, 112,5 GB/s) antes de realizar uma única troca compacta de ativações pelo PCIe 3.0 x4 com a CMP 170HX.


3. **Divisão por Tensor (`split_mode = "tensor"`):** Fatia projeções densas ao longo da dimensão oculta com `AllReduce` por camada, indicada quando todas as GPUs envolvidas estão conectadas por ponte NVLink de alta largura de banda.

### 3.2 Limiar de Carga Selecionável por GPU e Migração Assíncrona (Swap 1:1)

Como placas heterogêneas possuem capacidades de memória e largura de banda muito distintas (ex.: CMP 170HX com HBM2e a ~1,5 TB/s vs. RTX 3090 com GDDR6X a ~936 GB/s), o `LayerExpertBalancer` não trata todas as GPUs com um teto uniforme:

* **Capacidade e Limiar de Carga Configuráveis por GPU:** Cada dispositivo possui sua cota alvo (`gpu_ratios`, derivada proporcionalmente à sua VRAM máxima ou banda efetiva) e seu próprio **limiar de sobrecarga antes de transferir** (`gpu_load_thresholds`, ex.: `1.35` na CMP 170HX e `1.20` nas RTX 3090). Uma transferência só é cogitada se a carga relativa daquela GPU específica ultrapassar o limiar configurado para ela e existir outra GPU operando abaixo da sua cota esperada.
* **Filtro de Aglomeração Prolongada (EMA):** O balanceador acompanha a frequência de ativação de cada *expert* via Média Móvel Exponencial de janela longa (`ema_decay = 0.995`, avaliada a cada `256` tokens), ignorando picos passageiros de roteamento.
* **Troca Física 1:1 sem Realocação de VRAM:** Quando uma GPU excede seu limiar individual de forma sustentada, o motor seleciona o *expert* mais quente da GPU sobrecarregada e o *expert* mais frio da GPU ociosa e executa um **swap 1:1** usando um *buffer* de *staging* pré-alocado de 1 *expert* (~5 MB) em uma *stream* DMA dedicada de baixa prioridade (`rebalance_stream`), sem fragmentar a memória e sem bloquear a `compute_stream`.

### 3.3 Co-Design com Decodificação Especulativa (MTP)

Para anular o impacto residual de latência do barramento PCIe 3.0 x4 no modo multi-GPU:

1. **Rascunho Local (`draft_steps = 3`):** O módulo MTP reside integralmente na GPU principal (`mtp_device = 0`, CMP 170HX) e gera até `K` tokens especulativos localmente, sem cruzar o PCIe.
2. **Verificação em Lote (`batch = K + 1`):** Os `K + 1` tokens atravessam o *backbone* distribuído em uma única passada em lote, amortizando a sincronização P2P/PCIe para validar até **4 tokens por ciclo**.
3. **Checkpoint e Rollback Híbrido (QSA + Gated DeltaNet):** Antes da passada especulativa, o motor salva o comprimento do KV Cache (camadas QSA) e o *snapshot* dos estados recorrentes das camadas *Gated DeltaNet*. Após a verificação, trunca o KV Cache e restaura/avança o estado do DeltaNet exatamente até `accepted_count`.
4. **Barreira de Rebalanceamento:** Qualquer *swap* 1:1 de *experts* pendente na `rebalance_stream` só tem seu ponteiro lógico (`routing_table`) comitado **após** o término da verificação MTP, garantindo consistência determinística durante todo o *forward* especulativo.

### 3.4 Mecanismo Zero-Break CUDA Graph para o PLE (Engram)

Quando executado em GPU única (Fase 1) com a tabela PLE de 28,8 GB na RAM do host:

1. **Alocação UVA Pinned:** O buffer de troca (`ple_mailbox`) é alocado via `cudaHostAlloc(..., cudaHostAllocMapped)` e o arquivo PLE é mapeado com `mlock`/`MAP_POPULATE` na RAM DDR3.
2. **Thread Dedicada em Core Isolado:** Uma thread Rust fixada em núcleo físico (`core_affinity`) faz *busy-poll* em cache L1 sobre um contador atômico de sequência.
3. **Sincronização Intra-Grafo:** Dentro do *CUDA Graph* capturado, a GPU escreve o `token_id` na *mailbox*, executa `cuStreamWaitValue32` aguardando o flag de conclusão da CPU e lê imediatamente o vetor de *embedding* resultante via DMA PCIe sem interromper o pipeline da GPU.

---

## 4. Topologia Multi-GPU, Orçamento de Memória e Configuração

O **Secret Engine** opera em perfis de implantação configuráveis via `engine.toml`:

### Fase 1: Nó Único — CMP 170HX Desbloqueada (`sm_80`)

* **Estratégia:** Execução monolítica 100% na HBM2e (~1,55 TB/s), com tabela PLE na RAM do host via ponte UVA.
* **Orçamento de VRAM (Modelo Completo 512 Experts vs. Modelo REAM-320E):**

| Alocação | Qwen3.8-FN Original (512E) | Qwen3.8-FN REAM-320E |
| --- | --- | --- |
| **Backbone W4A16 + Camadas BF16** | ~63,5 GB | ~43,0 GB |
| **MTP Draft Head (W4A16 `G32`)** | ~2,2 GB | ~2,2 GB |
| **KV Cache QSA (`INT8`, 256k tokens)** | ~8,9 GB | ~8,9 GB |
| **Estados GDN + Buffers / CUDA Graphs** | ~2,4 GB | ~2,4 GB |
| **Total na CMP 170HX (80 GB)** | **~77,0 GB** (Cabe 100% com 256k + MTP) | **~56,5 GB** (Folga de 23,5 GB para *batching*) |

### Fase 2: Pool Heterogêneo — CMP 170HX + 1x ou 2x RTX 3090 (NVLink)

* **Topologia de 2 Domínios:**
* **Domínio A (`GPU 0` — CMP 170HX, `sm_80`):** Hospeda `embed_tokens`, `lm_head`, KV Cache QSA, módulo **MTP** e a maior parcela proporcional dos *experts* de cada camada (~72% no par 170HX+3090; ~57% no trio 170HX+2x3090), priorizando os *experts* mais acionados estatisticamente.
* **Domínio B (`GPU 1` [+ `GPU 2` via ponte NVLink 112,5 GB/s] — RTX 3090 24 GB, `sm_86`):** Hospeda a parcela complementar proporcional dos *experts* de cada camada (~28% ou ~43% divididos entre as duas 3090) e a **tabela Engram/PLE completa de 28,8 GB** diretamente na VRAM GDDR6X, eliminando 100% do acesso à RAM/NVMe durante a inferência.


* **Orçamento de Latência por Token (48 Camadas MoE + MTP `K=3`):**
* Overhead de comunicação (NVLink local ~2 µs + fronteira PCIe 3.0 x4 ~15 µs): **~1,2 – 2,2 ms por passada em lote**, sustentando **> 155–230+ tk/s** em agente único com MTP e **> 260–340+ tk/s** agregados com 2 agentes paralelos.



### Exemplo de Configuração (`engine.toml`)

```toml
[hardware]
device_ids = [0, 1, 2]                   # 0: CMP 170HX (80GB), 1 e 2: RTX 3090 (24GB cada via NVLink)
split_mode = "expert"                    # "layer" | "expert" (proporcional por camada) | "tensor"
gpu_ratios = [0.57, 0.215, 0.215]        # Proporcional à VRAM/capacidade de cada placa
enable_p2p = true                        # Ativa NVLink entre 3090s + P2P direto PCIe (ACS desativado)

[expert_rebalance]
enabled = true
ema_decay = 0.995                        # Janela longa (~200 tokens) para filtrar picos passageiros
check_interval_tokens = 256              # Intervalo de avaliação após commit de tokens
# Limiar de carga individual por GPU (proporcional à capacidade/VRAM de cada placa) antes de transferir
gpu_load_thresholds = [1.35, 1.20, 1.20] # Ex.: 170HX tolera até +35% sobre sua cota; 3090s até +20%
max_swaps_per_check = 2                  # Máximo de swaps 1:1 por ciclo na stream DMA secundária

[mtp]
enabled = true
draft_model_path = "/models/MTP/mtp-Qwen3.8-Flash-Next-W4A16-G32"
draft_steps = 3                          # Gera 3 rascunhos -> verifica 4 tokens por passada
mtp_device = 0                           # Executa draft head localmente na CMP 170HX

```

---

## 5. Interface de Comunicação e Integração (Secret Agency)

O `engine-server` expõe uma interface dupla para compatibilidade imediata com ferramentas padrão e integração nativa de baixa latência com o orquestrador **Secret Agency**:

### 5.1 API HTTP/SSE Compatível com vLLM / OpenAI (Porta `8000`)

* `POST /v1/chat/completions` — Suporte completo a *streaming* SSE, `reasoning_content` (tags `<think>`), *tool calling* e `response_format` (`json_schema` / `grammar` via `llguidance`).
* `POST /v1/completions` — Inferência bruta com controle de logprobs.
* `GET /v1/models` — Metadados do modelo ativo, janela máxima (262.144), `split_mode` ativo e status do MTP.
* `GET /metrics` — Métricas Prometheus em tempo real (`secret_engine_decode_tps`, `secret_engine_prefill_tps`, `secret_engine_qsa_cache_hit_ratio`, `secret_engine_mtp_acceptance_rate`, `secret_engine_vram_used_bytes`, `secret_engine_gpu_expert_load_ratio`, `secret_engine_expert_swaps_total`).

### 5.2 Canal Direto Secret Agency (Unix Domain Socket + Valkey Streams)

* Quando iniciado com `--agency-valkey redis://valkey:6379`, o motor publica chunks de tokens e telemetria diretamente via `XADD` no stream da tarefa (`agency:stream:{task_id}`), eliminando o hop HTTP/JSON entre o motor de inferência e o painel Vue 3 da Secret Agency.

---

## 6. Pipeline de Conversão (`secret-convert`)

Para evitar depender de conversões pesadas em Python no servidor de produção, o utilitário Rust `secret-convert` prepara os artefatos offline:

1. **Entrada Suportada:**
* Checkpoints Hugging Face Safetensors (`BF16` ou `AWQ W4A16`, incluindo variantes `REAM-320E`).
* Arquivos GGUF existentes (`Q4_0`, `Q4_1`, `UD-IQ3_XXS`), extraindo escalas e repacotando blocos para o layout tensor-core Marlin.


2. **Saída `.sengine` (Diretório Estruturado):**
* `manifest.json`: Topologia exata das 48 camadas (quais são GDN vs. QSA), dimensões `hidden=2560`, `moe_intermediate=640`, mapa de quantização por tensor e *checksums* Blake3.
* `backbone.sengine`: Shards alinhados em fronteiras de página de 4 KB para `mmap` direto via `cudaHostRegister` / `cuFileRead` (GPUDirect Storage).
* `ple_table.bin`: Tabela N-gram/Engram contígua otimizada para leitura aleatória sem metadados GGUF.
* `mtp.sengine`: Módulo MTP opcional carregado sob demanda via flag `--enable-mtp`.



---

## 7. Roadmap de Implementação (Milestones)

### Milestone 1 — Fundação Rust + Kernel `FlashQSA` & `Marlin MoE` (`sm_80` / `sm_86`)

* Criar o workspace Cargo com compilação dual-arch (`sm_80` e `sm_86`) e o conversor `secret-convert` para gerar `backbone.sengine` em `W4A16`.
* Implementar os kernels CUDA `marlin_moe.cu` (Top-10 experts com suporte a `expert_to_slot`) e `gated_deltanet.cu`.
* Implementar `flash_qsa.cu` com KV Cache `INT8` e seleção `top_k = 2048`.
* **Critério de Aceite:** Gerar tokens em prompt de **200k tokens** na CMP 170HX mantendo **> 45 tk/s** (degradação < 10% em relação ao contexto vazio).

### Milestone 2 — Ponte UVA Zero-Break CUDA Graph + Servidor HTTP/SSE

* Implementar `ple_uva_bridge.cu` com `cuStreamWaitValue32` para manter o *CUDA Graph* contínuo com o PLE na RAM.
* Subir `engine-server` (`axum`) com API OpenAI/vLLM compatível e `llguidance` para JSON Schema.
* **Critério de Aceite:** Conectar o `Secret Agency` / cliente OpenAI e validar geração contínua sem sincronização CPU por camada.

### Milestone 3 — Speculative Decoding (MTP) com Rollback Híbrido

* Integrar `mtp.sengine` (`W4A16-G32`), verificação em lote `K + 1` e *checkpoint/rollback* conjunto do KV Cache QSA e dos estados recorrentes do *Gated DeltaNet*.
* **Critério de Aceite:** Atingir **> 85–110 tk/s** efetivos em nó único em tarefas de código e raciocínio.

### Milestone 4 — Escalonamento Multi-GPU (`CMP 170HX + 1x/2x RTX 3090 NVLink`)

* Implementar `MultiGpuContext` (P2P/NVLink + `rebalance_stream`) e `LayerExpertBalancer` com modos selecionáveis (`layer`, `expert`, `tensor`), alocação proporcional de *experts* por camada e **limiares de carga configuráveis por GPU** (`gpu_load_thresholds`) antes de disparar *swaps* 1:1 em segundo plano.
* Mover os 28,8 GB do PLE e o MTP integralmente para a VRAM do pool heterogêneo e validar verificação MTP em lote sobre o barramento híbrido NVLink + PCIe 3.0 x4.
* **Critério de Aceite:** Operação 100% residente em VRAM com **> 150 tk/s** por agente com MTP ativo e balanceamento estável sob cargas assimétricas.