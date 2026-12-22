<!-- omit in toc -->

# awesome-LLMs [![Awesome](https://awesome.re/badge-flat2.svg)](https://awesome.re)

[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#how-to-contribute)
[![Maintained](https://img.shields.io/badge/maintained-yes-brightgreen.svg)](https://github.com/jd-coderepos/awesome-llms/commits/main)
[![Last commit](https://img.shields.io/github/last-commit/jd-coderepos/awesome-llms)](https://github.com/jd-coderepos/awesome-llms/commits/main)
[![ORKG comparison](https://img.shields.io/badge/ORKG-comparison-blue.svg)](https://orkg.org/comparison/R609337/)
[![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]

A compilation of AWESOME things of Large Language Models (LLMs) is presented. Each LLM is detailed through a structured summary, highlighting shared characteristics for easy comparison. This structured approach aligns with the next-generation scholarly communication standards, allowing seamless integration into any Scholarly Knowledge Graph (SKG). A prime example is the machine-actionable [review article](https://orkg.org/review/R609546) on the Open Research Knowledge Graph ([ORKG](https://orkg.org/)) or the [comprehensive comparison](https://orkg.org/comparison/R609337/) of LLMs.


## Table of Contents

- [Models by Year](#models-by-year)
- [Organizations](#organizations)
- [How to Contribute](#how-to-contribute)
- [Exporting into a structured format](#exporting-into-a-structured-format)
- [License](#license)

<!-- index:start -->

## Models by Year

357 models, newest first. Each name links to the full structured description.

### 2026

Full descriptions: [models/2026.md](models/2026.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [INTELLECT-4](models/2026.md#intellect-4) | Prime Intellect | 2026-12-21 | 284B total, 13B activated | Open, MIT license | [link](https://arxiv.org/abs/2612.35428) |
| [Nemotron-Labs Cascade-3](models/2026.md#nemotron-labs-cascade-3) | NVidia | 2026-12-18 | 30B total, 3B activated | OpenMDW License 1.1 | [link](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) |
| [Mistral 5 Flash Preview](models/2026.md#mistral-5-flash-preview) | Mistral AI | 2026-12-17 | 422.1B total, 24.1B activated | Mistral 5 Ecosystem Open-Weight License | [link](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) |
| [Matilda Quokka 1](models/2026.md#matilda-quokka-1) | Maincode | 2026-12-17 | 39.1B, plus a 0.46B image encoder | Open, Apache 2.0 | [link](https://huggingface.co/Maincode/Matilda-Quokka-1-40B) |
| [edama-petit 0.1](models/2026.md#edama-petit-01) | Third Intelligence | 2026-12-16 | 31.2B total, 3.2B activated | Open, Apache 2.0 | [link](https://huggingface.co/third-intelligence/edama-petit-0.1-31b-a3b) |
| [Hydra 1 Flash](models/2026.md#hydra-1-flash) | Perplexity AI | 2026-12-16 | 321B | Open, MIT license | [link](https://r2cdn.perplexity.ai/research/perplexity-hydra-1.pdf) |
| [Apriel Agent Preview](models/2026.md#apriel-agent-preview) | ServiceNow | 2026-12-15 | 26B total, 4B activated | Open, MIT license | [link](https://arxiv.org/abs/2612.25636) |
| [Nex N3-266B-Base](models/2026.md#nex-n3-266b-base) | Shanghai Innovation Institute | 2026-12-12 | 266B total, 13.8B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2612.19608) |
| [Nanbeige4.3-3B](models/2026.md#nanbeige43-3b) | Boss Zhipin | 2026-12-08 | 3B (without embeddings) | Open, Apache 2.0 | [link](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) |
| [Qwen4-35B-A3B](models/2026.md#qwen4-35b-a3b) | Alibaba Cloud | 2026-12-04 | 35B total, 3B activated, plus 20B of n-gram embeddings and a 2B multi-token prediction module | Open, Apache 2.0 | [link](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| [MedGemma 2](models/2026.md#medgemma-2) | Google | 2026-12-03 | E4B, 26B (4B activated) | Health AI Developer Foundations Terms of Use | [link](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) |
| [Molmo 3](models/2026.md#molmo-3) | Allen Institute for AI | 2026-12-03 | 4B, 8B | Open, Apache 2.0 | [link](https://huggingface.co/allenai/Molmo3-8B) |
| [MiniCPM5-15B-A2.5B](models/2026.md#minicpm5-15b-a25b) | Tsinghua University, and ModelBest | 2026-12-03 | 15B total, 2.5B activated | Open, Apache 2.0 | [link](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) |
| [LFM3](models/2026.md#lfm3) | Liquid AI | 2026-11-30 | 1.73B | LFM Open License v1.0 | [link](https://arxiv.org/abs/2612.00514) |
| [Aion 1.0 Instruct](models/2026.md#aion-10-instruct) | Microsoft | 2026-11-18 | 2.3B | Open, MIT license | [link](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) |
| [MNN-Pocket-0.3B](models/2026.md#mnn-pocket-03b) | Taobao and Tmall Group | 2026-11-09 | 0.3B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2611.12311) |
| [ERNIE 5.5 Flash](models/2026.md#ernie-55-flash) | Baidu | 2026-11-05 | 280B total, 14B activated | ERNIE 5.5 Flash Base Model License (Base), Apache 2.0 (Preview) | [link](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) |
| [Inkling 2](models/2026.md#inkling-2) | Thinking Machines Lab | 2026-11-05 | 594B total, 17B activated (Small), 26.4B total (Mini) | Open, Apache 2.0 | [link](https://huggingface.co/thinkingmachines/Inkling-2-Small) |
| [Hy4](models/2026.md#hy4) | Tencent | 2026-11-04 | 770B total, 49B activated | Tencent Hy License | [link](https://huggingface.co/tencent/Hy4) |
| [LongCat-2.5](models/2026.md#longcat-25) | Meituan | 2026-11-02 | 1.6T total, about 48B activated | Open, MIT license | [link](https://huggingface.co/meituan-longcat/LongCat-2.5) |
| [Kimi K3.1 Pro](models/2026.md#kimi-k31-pro) | Moonshot AI | 2026-10-23 | 2.8T total, 104B activated | Kimi K3.1 Pro License | [link](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) |
| [MiniMax-M3.1-Flash](models/2026.md#minimax-m31-flash) | MiniMax | 2026-10-19 | About 428B total, 23B activated | MiniMax Community License | [link](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) |
| [MiMo-V2.6](models/2026.md#mimo-v26) | Xiaomi | 2026-10-08 | 310B (15B activated, Flash), 1.02T (42B activated, Pro) | Open, MIT license | [link](https://arxiv.org/abs/2610.11959) |
| [Mistral Large 4](models/2026.md#mistral-large-4) | Mistral AI | 2026-10-06 | About 1T total, 49B activated (52B with embeddings and output layers) | Mistral Ecosystem Open-Weight License (modified MIT) | [link](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) |
| [Bienenelfe 1](models/2026.md#bienenelfe-1) | Aleph Alpha | 2026-10-03 | 78B total, 3.5B activated | Open, Apache 2.0 | [link](https://huggingface.co/Aleph-Alpha/Bienenelfe-1) |
| [Step 5 Preview](models/2026.md#step-5-preview) | StepFun | 2026-09-20 | 600B total, 27B activated | StepFun Model License 1.0 | [link](https://huggingface.co/stepfun-ai/Step-5-Preview) |
| [DeepSeek-V4.1-Flash](models/2026.md#deepseek-v41-flash) | DeepSeek-AI | 2026-09-17 | 552B backbone, 16B activated in decoding and 8B in prefill | Open, MIT license | [link](https://arxiv.org/abs/2609.19969) |
| [SEA-LION v4.8](models/2026.md#sea-lion-v48) | AI Singapore | 2026-09-16 | 30B (3B activated), 120B (12B activated) | Open, MIT license | [link](https://arxiv.org/abs/2609.18310) |
| [Instella-MoE](models/2026.md#instella-moe) | AMD | 2026-09-01 | 16B total, 2.8B activated | Research-only RAIL license | [link](https://arxiv.org/abs/2609.00791) |
| [A.X K2](models/2026.md#ax-k2) | SK Telecom | 2026-08-31 | 688B total, 33B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2608.30181) |
| [Qwen3.8-Flash-Next](models/2026.md#qwen38-flash-next) | Alibaba Cloud | 2026-08-26 | 125B total, 6B activated, plus 51B of n-gram embeddings | Qwen Community License 1.0 | [link](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| [Granite 4.2](models/2026.md#granite-42) | IBM | 2026-08-25 | 3B, 8B, 30B | Open, Apache 2.0 | [link](https://huggingface.co/ibm-granite/granite-4.2-30b) |
| [Palmyra x6](models/2026.md#palmyra-x6) | Writer | 2026-08-17 | 744B total, 40B activated | Writer commercial license | [link](https://arxiv.org/abs/2608.16620) |
| [GLM-5.3](models/2026.md#glm-53) | Zhipu AI | 2026-08-14 | About 743B total | GLM-5.3 License (GLM-5.3-Flash is MIT) | [link](https://huggingface.co/zai-org/GLM-5.3) |
| [Intern-S2-Preview](models/2026.md#intern-s2-preview) | Shanghai AI Laboratory | 2026-08-13 | 35B, 397B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2608.13505) |
| [Nemotron 3.5 Super and Lightning](models/2026.md#nemotron-35-super-and-lightning) | NVidia | 2026-08-11 | 120B total, 12B activated (Super); 30B total, 3B activated (Lightning) | OpenMDW License 1.1 | [link](https://arxiv.org/abs/2610.38095) |
| [Muse Glimmer](models/2026.md#muse-glimmer) | Meta AI | 2026-08-10 | 29.6B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2610.24628) |
| [Motif 3](models/2026.md#motif-3) | Motif Technologies | 2026-08-10 | 314B total, 13.2B activated | Open, MIT license | [link](https://arxiv.org/abs/2608.09119) |
| [K-EXAONE 2.0](models/2026.md#k-exaone-20) | LG AI Research | 2026-08-05 | 750B total, 37B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2608.04505) |
| [LLaDA MoE v2](models/2026.md#llada-moe-v2) | Renmin University of China, and Ant Group | 2026-08-04 | 30B total, 3B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2608.03457) |
| [Qwen3.8](models/2026.md#qwen38) | Alibaba Cloud | 2026-08-03 | 27B, 2.4T (95B activated) | Qwen3.8-Max License (2.4T), Apache 2.0 (27B) | [link](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) |
| [Kimi K3](models/2026.md#kimi-k3) | Moonshot AI | 2026-07-27 | 2.8T total, 104B activated | Kimi K3 License | [link](https://arxiv.org/abs/2607.24653) |
| [Apertus 1.5](models/2026.md#apertus-15) | Swiss AI Initiative | 2026-07-24 | 8B, 70B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2610.15542) |
| [Solar Open 2](models/2026.md#solar-open-2) | Upstage | 2026-07-22 | 250B total, 15B activated | Upstage Solar License | [link](https://arxiv.org/abs/2607.20062) |
| [Inkling](models/2026.md#inkling) | Thinking Machines Lab | 2026-07-15 | 975B total, 41B activated | Open, Apache 2.0 | [link](https://huggingface.co/thinkingmachines/Inkling) |
| [Mach-Mind-4-Flash](models/2026.md#mach-mind-4-flash) | Li Auto | 2026-07-10 | 35B total, 3B activated |  | [link](https://arxiv.org/abs/2607.09375) |
| [GLM-5.2](models/2026.md#glm-52) | Zhipu AI | 2026-06-16 | 753B | Open, MIT license | [link](https://huggingface.co/zai-org/GLM-5.2) |
| [Ling 2.6 and Ring 2.6](models/2026.md#ling-26-and-ring-26) | Ant Group | 2026-06-13 | 104B (Flash), 1T | Open, MIT license | [link](https://arxiv.org/abs/2606.15079) |
| [Nemotron 3 Ultra](models/2026.md#nemotron-3-ultra) | NVidia | 2026-06-12 | 550B total, 55B active | OpenMDW License 1.1 | [link](https://arxiv.org/abs/2606.15007) |
| [DiffusionGemma](models/2026.md#diffusiongemma) | Google DeepMind | 2026-06-10 | 25.2B total, 3.8B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2608.00146) |
| [North Mini Code](models/2026.md#north-mini-code) | Cohere | 2026-06-09 | 30B total, 3B activated | Open, Apache 2.0 | [link](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) |
| [MiniMax-M3](models/2026.md#minimax-m3) | MiniMax | 2026-06-01 | About 428B total, 23B activated | MiniMax Community License | [link](https://huggingface.co/MiniMaxAI/MiniMax-M3) |
| [Mellum 2](models/2026.md#mellum-2) | JetBrains | 2026-05-29 | 12B total, 2.5B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2605.31268) |
| [Step 3.7 Flash](models/2026.md#step-37-flash) | StepFun | 2026-05-28 | 198B total (196B language, 1.8B vision), about 11B activated | Open, Apache 2.0 | [link](https://huggingface.co/stepfun-ai/Step-3.7-Flash) |
| [Laguna M.1 and XS.2](models/2026.md#laguna-m1-and-xs2) | Poolside | 2026-05-26 | 33.4B (3B activated, XS.2), 225.8B (23B activated, M.1) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2605.27605) |
| [Command A+](models/2026.md#command-a) | Cohere | 2026-05-20 | 218B total, 25B activated | Open, Apache 2.0 | [link](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) |
| [Phoenix-VL 1.5 Medium](models/2026.md#phoenix-vl-15-medium) | HTX, and Mistral AI | 2026-05-11 | 123B |  | [link](https://arxiv.org/abs/2605.10391) |
| [ZAYA1-8B](models/2026.md#zaya1-8b) | Zyphra | 2026-05-06 | 8B total, 700M activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2605.05365) |
| [Mistral Medium 3.5](models/2026.md#mistral-medium-35) | Mistral AI | 2026-04-29 | 128B | Modified MIT license | [link](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B) |
| [MiMo-V2.5](models/2026.md#mimo-v25) | Xiaomi | 2026-04-28 | 310B (15B activated, V2.5), 1.02T (42B activated, V2.5-Pro) | Open, MIT license | [link](https://huggingface.co/XiaomiMiMo/MiMo-V2.5) |
| [DeepSeek-V4](models/2026.md#deepseek-v4) | DeepSeek-AI | 2026-04-26 | 284B (13B activated, Flash), 1.6T (49B activated, Pro) | Open, MIT license | [link](https://arxiv.org/abs/2606.19348) |
| [Kimi K2.6](models/2026.md#kimi-k26) | Moonshot AI | 2026-04-20 | 1T total, 32B activated | Modified MIT license | [link](https://huggingface.co/moonshotai/Kimi-K2.6) |
| [Qwen3.5-Omni](models/2026.md#qwen35-omni) | Alibaba Cloud | 2026-04-17 | Hundreds of billions (exact size not disclosed) | Closed source, available through API (Alibaba Cloud) | [link](https://arxiv.org/abs/2604.15804) |
| [Qwen3.6](models/2026.md#qwen36) | Alibaba Cloud | 2026-04-15 | 27B, 35B (3B activated) | Open, Apache 2.0 | [link](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| [EXAONE 4.5](models/2026.md#exaone-45) | LG AI Research | 2026-04-09 | 33B | EXAONE AI Model License | [link](https://arxiv.org/abs/2604.08644) |
| [Olmo Hybrid](models/2026.md#olmo-hybrid) | Allen Institute for AI | 2026-04-03 | 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2604.03444) |
| [LLM-jp-4](models/2026.md#llm-jp-4) | National Institute of Informatics | 2026-04-03 | 8B, 32B (3B activated) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2610.19331) |
| [Gemma 4](models/2026.md#gemma-4) | Google DeepMind | 2026-04-02 | E2B (2.3B effective), E4B (4.5B effective), 12B, 26B (3.8B activated), 31B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2607.02770) |
| [KAT-Coder-V2](models/2026.md#kat-coder-v2) | Kuaishou | 2026-03-29 | Not disclosed | Proprietary | [link](https://arxiv.org/abs/2603.27703) |
| [AMALIA](models/2026.md#amalia) | AMALIA Project | 2026-03-27 | 9B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2603.26511) |
| [Mistral Small 4](models/2026.md#mistral-small-4) | Mistral AI | 2026-03-16 | 119B total, 6.5B activated | Open, Apache 2.0 | [link](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) |
| [Tiny Aya](models/2026.md#tiny-aya) | Cohere | 2026-03-12 | 3.35B | Creative Commons Attribution-NonCommercial 4.0 | [link](https://arxiv.org/abs/2603.11510) |
| [Sabiá-4](models/2026.md#sabiá-4) | Maritaca AI | 2026-03-10 | Not disclosed | Proprietary | [link](https://arxiv.org/abs/2603.10213) |
| [Qwen3-Coder-Next](models/2026.md#qwen3-coder-next) | Alibaba Cloud | 2026-02-28 | 80B total, 3B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2603.00729) |
| [Trinity Large](models/2026.md#trinity-large) | Arcee AI | 2026-02-19 | 6B (1B activated, Nano), 26B (3B activated, Mini), 400B (13B activated, Large) | OpenMDW License 1.1 | [link](https://arxiv.org/abs/2602.17004) |
| [Sarvam-105B](models/2026.md#sarvam-105b) | Sarvam AI | 2026-02-18 | 30B, 105B (10.3B activated) | Open, Apache 2.0 | [link](https://huggingface.co/sarvamai/sarvam-105b) |
| [GLM-5](models/2026.md#glm-5) | Zhipu AI | 2026-02-17 | 744B total, 40B active | Open, MIT license | [link](https://arxiv.org/abs/2602.15763) |
| [Qwen3.5](models/2026.md#qwen35) | Alibaba Cloud | 2026-02-16 | 397B total, 17B activated | Open, Apache 2.0 | [link](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| [Step 3.5 Flash](models/2026.md#step-35-flash) | StepFun | 2026-02-11 | 196B total, 11B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2602.10604) |
| [EuroLLM-22B](models/2026.md#eurollm-22b) | EuroLLM Project | 2026-02-05 | 22B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2602.05879) |
| [ERNIE 5.0](models/2026.md#ernie-50) | Baidu | 2026-02-04 | Trillion-parameter scale (exact size not disclosed) | Closed source | [link](https://arxiv.org/abs/2602.04705) |
| [Kimi K2.5](models/2026.md#kimi-k25) | Moonshot AI | 2026-02-02 | 1.04T total, 32B activated | Modified MIT License | [link](https://arxiv.org/abs/2602.02276) |
| [A.X K1](models/2026.md#ax-k1) | SK Telecom | 2026-01-14 | 519B total, 33B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2601.09200) |
| [Solar Open](models/2026.md#solar-open) | Upstage | 2026-01-11 | 102B total, 12B activated | Upstage Solar License | [link](https://arxiv.org/abs/2601.07022) |
| [Jamba2](models/2026.md#jamba2) | AI21 | 2026-01-08 | 3B, 52B (12B activated) | Open, Apache 2.0 | [link](https://huggingface.co/ai21labs/AI21-Jamba2-Mini) |
| [MiMo-V2-Flash](models/2026.md#mimo-v2-flash) | Xiaomi | 2026-01-06 | 309B total, 15B active | Open, MIT license | [link](https://arxiv.org/abs/2601.02780) |
| [NorwAI LLMs](models/2026.md#norwai-llms) | NorwAI | 2026-01-06 | 369M, 3B, 7B, 23B, 24B, 47B (8x7B) | Available to Nordic organizations, companies and students for research and experimental use | [link](https://arxiv.org/abs/2601.03034) |
| [Falcon-H1R](models/2026.md#falcon-h1r) | Technology Innovation Institute | 2026-01-05 | 7B | Falcon LLM License | [link](https://arxiv.org/abs/2601.02346) |
| [K-EXAONE](models/2026.md#k-exaone) | LG AI Research | 2026-01-05 | 236B total, 23B activated | K-EXAONE AI Model License | [link](https://arxiv.org/abs/2601.01739) |
| [IQuest-Coder-V1](models/2026.md#iquest-coder-v1) | IQuest Research | 2026-01-01 | 7B, 14B, 40B | Modified MIT license | [link](https://arxiv.org/abs/2603.16733) |

### 2025

Full descriptions: [models/2025.md](models/2025.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [Nemotron 3 Nano](models/2025.md#nemotron-3-nano) | NVidia | 2025-12-23 | 31.6B total, 3.2B activated | NVIDIA Nemotron Open Model License | [link](https://arxiv.org/abs/2512.20848) |
| [GLM-4.7](models/2025.md#glm-47) | Zhipu AI | 2025-12-22 | 358B | Open, MIT license | [link](https://huggingface.co/zai-org/GLM-4.7) |
| [Kanana-2](models/2025.md#kanana-2) | Kakao | 2025-12-19 | 30B total, 3B activated | Kanana License | [link](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct) |
| [Sigma-MoE-Tiny](models/2025.md#sigma-moe-tiny) | Microsoft | 2025-12-18 | 20B total, 0.5B activated |  | [link](https://arxiv.org/abs/2512.16248) |
| [INTELLECT-3](models/2025.md#intellect-3) | Prime Intellect | 2025-12-18 | 106B total, 12B activated | Open, MIT license | [link](https://arxiv.org/abs/2512.16144) |
| [Olmo 3](models/2025.md#olmo-3) | Allen Institute for AI | 2025-12-15 | 7B, 32B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2512.13961) |
| [LLaDA2.0](models/2025.md#llada20) | Ant Group | 2025-12-10 | 16B (mini), 100B (flash) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2512.15745) |
| [Devstral 2](models/2025.md#devstral-2) | Mistral AI | 2025-12-09 | 24B, 123B | Modified MIT license (123B), Apache 2.0 (24B) | [link](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512) |
| [PCMind-2.1-Kaiyuan-2B](models/2025.md#pcmind-21-kaiyuan-2b) | Tsinghua University, Peng Cheng Laboratory, and Beijing Houdu Technology | 2025-12-08 | 2B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2512.07612) |
| [Nanbeige4-3B](models/2025.md#nanbeige4-3b) | Boss Zhipin | 2025-12-06 | 3B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2512.06266) |
| [Ministral 3](models/2025.md#ministral-3) | Mistral AI | 2025-12-02 | 3B, 8B, 14B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2601.08584) |
| [Mistral Large 3](models/2025.md#mistral-large-3) | Mistral AI | 2025-12-02 | 675B total, 41B activated | Open, Apache 2.0 | [link](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512) |
| [DeepSeek-V3.2](models/2025.md#deepseek-v32) | DeepSeek-AI | 2025-12-02 | 685B (Hugging Face checkpoint) | Open, MIT license | [link](https://arxiv.org/abs/2512.02556) |
| [LFM2](models/2025.md#lfm2) | Liquid AI | 2025-11-28 | 350M, 700M, 1.2B, 2.6B, 8.3B (1.5B activated) | LFM Open License v1.0 | [link](https://arxiv.org/abs/2511.23404) |
| [DeepSeekMath-V2](models/2025.md#deepseekmath-v2) | DeepSeek-AI | 2025-11-27 | 685B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2511.22570) |
| [Claude Opus 4.5](models/2025.md#claude-opus-45) | Anthropic | 2025-11-24 |  | Closed source, accessible through API | [link](https://www-cdn.anthropic.com/bf10f64990cfda0ba858290be7b8cc6317685f47.pdf) |
| [Gemini 3 Pro](models/2025.md#gemini-3-pro) | Google DeepMind | 2025-11-18 |  | Closed source, accessible through API | [link](https://deepmind.google/models/model-cards/gemini-3-pro/) |
| [Kimi K2 Thinking](models/2025.md#kimi-k2-thinking) | Moonshot AI | 2025-11-06 | 1T total, 32B activated | Modified MIT license | [link](https://huggingface.co/moonshotai/Kimi-K2-Thinking) |
| [Kimi Linear](models/2025.md#kimi-linear) | Moonshot AI | 2025-10-30 | 48B total, 3B activated | Open, MIT license | [link](https://arxiv.org/abs/2510.26692) |
| [Tongyi DeepResearch](models/2025.md#tongyi-deepresearch) | Alibaba Cloud | 2025-10-28 | 30.5B total, 3.3B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2510.24701) |
| [MiniMax-M2](models/2025.md#minimax-m2) | MiniMax | 2025-10-27 | 230B total, 10B activated | Modified MIT license | [link](https://huggingface.co/MiniMaxAI/MiniMax-M2) |
| [Ling 2.0](models/2025.md#ling-20) | Ant Group | 2025-10-25 | 16B (1.4B activated), 103B (6.1B activated), 1T (51B activated) | Open, MIT license | [link](https://arxiv.org/abs/2510.22115) |
| [Granite 4.0](models/2025.md#granite-40) | IBM | 2025-10-02 | 32B (H-Small) | Open, Apache 2.0 | [link](https://huggingface.co/ibm-granite/granite-4.0-h-small) |
| [Apriel-1.5-15B-Thinker](models/2025.md#apriel-15-15b-thinker) | ServiceNow | 2025-10-01 | 15B | Open, MIT license | [link](https://arxiv.org/abs/2510.01141) |
| [GLM-4.6](models/2025.md#glm-46) | Zhipu AI | 2025-09-30 | 357B | Open, MIT license | [link](https://huggingface.co/zai-org/GLM-4.6) |
| [Qwen3-VL](models/2025.md#qwen3-vl) | Alibaba Cloud | 2025-09-23 | 2B, 4B, 8B, 32B, 30B (3B activated), 235B (22B activated) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2511.21631) |
| [Qwen3-Omni](models/2025.md#qwen3-omni) | Alibaba Cloud | 2025-09-22 | About 35B in total (Thinker 30B, 3B activated) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2509.17765) |
| [Apertus](models/2025.md#apertus) | Swiss AI Initiative | 2025-09-17 | 8B, 70B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2509.14233) |
| [Hala](models/2025.md#hala) | King Abdullah University of Science and Technology | 2025-09-17 | 350M, 700M, 1.2B, 9B | CC BY-NC 4.0 (9B) | [link](https://arxiv.org/abs/2509.14008) |
| [Qwen3-Next](models/2025.md#qwen3-next) | Alibaba Cloud | 2025-09-10 | 80B total, 3B activated | Open, Apache 2.0 | [link](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) |
| [K2-Think](models/2025.md#k2-think) | Mohamed bin Zayed University of Artificial Intelligence | 2025-09-09 | 32B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2509.07604) |
| [PLaMo 2](models/2025.md#plamo-2) | Preferred Networks | 2025-09-05 | 8B, 31B | PLaMo Community License | [link](https://arxiv.org/abs/2509.04897) |
| [LongCat-Flash](models/2025.md#longcat-flash) | Meituan | 2025-09-01 | 560B total, 18.6B to 31.3B activated (about 27B on average) | Open, MIT license | [link](https://arxiv.org/abs/2509.01322) |
| [Hermes 4](models/2025.md#hermes-4) | Nous Research | 2025-08-25 | 14B, 70B, 405B | Llama 3 license (70B and 405B), Apache 2.0 (14B) | [link](https://arxiv.org/abs/2508.18255) |
| [Intern-S1](models/2025.md#intern-s1) | Shanghai AI Laboratory | 2025-08-21 | 241B total, 28B activated (Intern-S1-mini 8B) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2508.15763) |
| [Nemotron Nano 2](models/2025.md#nemotron-nano-2) | NVidia | 2025-08-20 | 9B, 12B | NVIDIA Open Model License | [link](https://arxiv.org/abs/2508.14444) |
| [Seed-OSS](models/2025.md#seed-oss) | ByteDance Seed | 2025-08-20 | 36B | Open, Apache 2.0 | [link](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct) |
| [gpt-oss](models/2025.md#gpt-oss) | OpenAI | 2025-08-08 | gpt-oss-120b: 116.8B total, 5.1B active; gpt-oss-20b: 20.9B total, 3.6B active | Open, Apache 2.0 | [link](https://arxiv.org/abs/2508.10925) |
| [GLM-4.5](models/2025.md#glm-45) | Zhipu AI | 2025-08-08 | 355B total, 32B activated (GLM-4.5-Air: 106B total) | Open, MIT license | [link](https://arxiv.org/abs/2508.06471) |
| [GPT-5](models/2025.md#gpt-5) | OpenAI | 2025-08-07 |  | Closed source, accessible through API | [link](https://arxiv.org/abs/2601.03267) |
| [Falcon-H1](models/2025.md#falcon-h1) | Technology Innovation Institute | 2025-07-30 | 0.5B, 1.5B, 1.5B-deep, 3B, 7B, 34B | Falcon LLM License | [link](https://arxiv.org/abs/2507.22448) |
| [AFM-4.5B](models/2025.md#afm-45b) | Arcee AI | 2025-07-29 | 4.5B | Open, Apache 2.0 | [link](https://huggingface.co/arcee-ai/AFM-4.5B) |
| [Kimi K2](models/2025.md#kimi-k2) | Moonshot AI | 2025-07-28 | 1T total, 32B activated | Modified MIT License | [link](https://arxiv.org/abs/2507.20534) |
| [Step-3](models/2025.md#step-3) | StepFun | 2025-07-25 | 321B total (316B language model plus 5B vision encoder), 38B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2507.19427) |
| [Voxtral](models/2025.md#voxtral) | Mistral AI | 2025-07-17 | 3B (Mini), 24B (Small) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2507.13264) |
| [EXAONE 4.0](models/2025.md#exaone-40) | LG AI Research | 2025-07-15 | 1.2B, 32B | EXAONE AI Model License (research use) | [link](https://arxiv.org/abs/2507.11407) |
| [Grok 4](models/2025.md#grok-4) | xAI | 2025-07-09 |  | Closed source, accessible through API | [link](https://x.ai/news/grok-4) |
| [SmolLM3](models/2025.md#smollm3) | Huggingface | 2025-07-08 | 3B | Open, Apache 2.0 | [link](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) |
| [MedGemma](models/2025.md#medgemma) | Google | 2025-07-07 | 4B, 27B | Health AI Developer Foundations Terms of Use | [link](https://arxiv.org/abs/2507.05201) |
| [GLM-4.1V-Thinking and GLM-4.5V](models/2025.md#glm-41v-thinking-and-glm-45v) | Zhipu AI | 2025-07-01 | 9B (GLM-4.1V-Thinking), 106B (12B activated, GLM-4.5V) | Open, MIT license | [link](https://arxiv.org/abs/2507.01006) |
| [ERNIE 4.5](models/2025.md#ernie-45) | Baidu | 2025-06-30 | 300B total, 47B activated (ERNIE-4.5-300B-A47B) | Open, Apache 2.0 | [link](https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-PT) |
| [Hunyuan-A13B](models/2025.md#hunyuan-a13b) | Tencent | 2025-06-27 | 80B total, 13B activated | Tencent Hunyuan A13B License | [link](https://arxiv.org/abs/2609.27284) |
| [HyperCLOVA X THINK](models/2025.md#hyperclova-x-think) | NAVER Cloud | 2025-06-27 | Not disclosed | Proprietary | [link](https://arxiv.org/abs/2506.22403) |
| [Gemma 3n](models/2025.md#gemma-3n) | Google DeepMind | 2025-06-26 | 5B (E2B), 8B (E4B) | Gemma Terms of Use | [link](https://ai.google.dev/gemma/docs/gemma-3n/model_card) |
| [Mercury](models/2025.md#mercury) | Inception Labs | 2025-06-17 | Not disclosed | Closed source, available through API | [link](https://arxiv.org/abs/2506.17298) |
| [MiniMax-M1](models/2025.md#minimax-m1) | MiniMax | 2025-06-16 | 456B total, 45.9B activated | Open, Apache 2.0 | [link](https://arxiv.org/abs/2506.13585) |
| [Kimi-Dev](models/2025.md#kimi-dev) | Moonshot AI | 2025-06-16 | 72B | Open, MIT license | [link](https://arxiv.org/abs/2509.23045) |
| [Magistral](models/2025.md#magistral) | Mistral AI | 2025-06-12 | Magistral Small: 24B (Magistral Medium not disclosed) | Apache 2.0 (Magistral Small); Magistral Medium is closed | [link](https://arxiv.org/abs/2506.10910) |
| [MiniCPM4](models/2025.md#minicpm4) | Tsinghua University, and ModelBest | 2025-06-09 | 0.5B, 8B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2506.07900) |
| [dots.llm1](models/2025.md#dotsllm1) | rednote hi lab | 2025-06-06 | 142B total, 14B activated | Open, MIT license | [link](https://arxiv.org/abs/2506.05767) |
| [Seed-Coder](models/2025.md#seed-coder) | ByteDance Seed | 2025-06-04 | 8.2B | Open, MIT license | [link](https://arxiv.org/abs/2506.03524) |
| [Hunyuan-TurboS](models/2025.md#hunyuan-turbos) | Tencent | 2025-05-21 | 560B total, 56B activated | Closed source, available through API (Tencent Cloud) | [link](https://arxiv.org/abs/2505.15431) |
| [Qwen3](models/2025.md#qwen3) | Alibaba Cloud | 2025-05-14 | 0.6B, 1.7B, 4B, 8B, 14B, 32B (dense); 30B-A3B and 235B-A22B (MoE) | Open, Apache 2.0 | [link](https://arxiv.org/abs/2505.09388) |
| [MiMo-7B](models/2025.md#mimo-7b) | Xiaomi | 2025-05-12 | 7B | Open, MIT license | [link](https://arxiv.org/abs/2505.07608) |
| [INTELLECT-2](models/2025.md#intellect-2) | Prime Intellect | 2025-05-12 | 32B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2505.07291) |
| [Llama-Nemotron](models/2025.md#llama-nemotron) | NVidia | 2025-05-02 | 8B (Nano), 49B (Super), 253B (Ultra) | NVIDIA Open Model License | [link](https://arxiv.org/abs/2505.00949) |
| [Phi-4-reasoning](models/2025.md#phi-4-reasoning) | Microsoft | 2025-04-30 | 14B | Open, MIT license | [link](https://arxiv.org/abs/2504.21318) |
| [DeepSeek-Prover-V2](models/2025.md#deepseek-prover-v2) | DeepSeek-AI | 2025-04-30 | 7B, 671B | DeepSeek Model License | [link](https://arxiv.org/abs/2504.21801) |
| [Kimi-Audio](models/2025.md#kimi-audio) | Moonshot AI | 2025-04-25 | 7B | MIT license, Apache 2.0 for parts derived from Qwen2.5 | [link](https://arxiv.org/abs/2504.18425) |
| [o3 and o4-mini](models/2025.md#o3-and-o4-mini) | OpenAI | 2025-04-16 |  | Closed source, accessible through API | [link](https://openai.com/index/o3-o4-mini-system-card/) |
| [BitNet b1.58 2B4T](models/2025.md#bitnet-b158-2b4t) | Microsoft | 2025-04-16 | 2B | Open, MIT license | [link](https://arxiv.org/abs/2504.12285) |
| [InternVL3](models/2025.md#internvl3) | Shanghai AI Laboratory | 2025-04-14 | 1B, 2B, 8B, 9B, 14B, 38B, 78B | MIT (code), Qwen License (InternVL3-78B weights) | [link](https://arxiv.org/abs/2504.10479) |
| [Kimi-VL](models/2025.md#kimi-vl) | Moonshot AI | 2025-04-10 | 16B total, 2.8B activated, plus a 400M vision encoder | Open, MIT license | [link](https://arxiv.org/abs/2504.07491) |
| [Pangu Ultra](models/2025.md#pangu-ultra) | Huawei | 2025-04-10 | 135B | Closed source, available to Huawei commercial customers | [link](https://arxiv.org/abs/2504.07866) |
| [Seed1.5-Thinking](models/2025.md#seed15-thinking) | ByteDance Seed | 2025-04-10 | 200B total, 20B activated | Closed source, available through API (Volcano Engine) | [link](https://arxiv.org/abs/2504.13914) |
| [Llama 4](models/2025.md#llama-4) | Meta AI | 2025-04-05 | 109B (17B activated, Scout), 400B (17B activated, Maverick) | Llama 4 Community License | [link](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) |
| [Nemotron-H](models/2025.md#nemotron-h) | NVidia | 2025-04-04 | 8B, 47B, 56B | NVIDIA Internal Scientific Research and Development Model License | [link](https://arxiv.org/abs/2504.03624) |
| [Dream 7B](models/2025.md#dream-7b) | University of Hong Kong, and Huawei Noah's Ark Lab | 2025-04-02 | 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2508.15487) |
| [Command A](models/2025.md#command-a) | Cohere | 2025-04-01 | 111B | CC-BY-NC 4.0 (research use) | [link](https://arxiv.org/abs/2504.00698) |
| [Qwen2.5-Omni](models/2025.md#qwen25-omni) | Alibaba Cloud | 2025-03-26 | 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2503.20215) |
| [Gemma 3](models/2025.md#gemma-3) | Google DeepMind | 2025-03-25 | 1B, 4B, 12B, 27B | Gemma Terms of Use | [link](https://arxiv.org/abs/2503.19786) |
| [Gemini 2.5](models/2025.md#gemini-25) | Google DeepMind | 2025-03-25 |  | Closed source, accessible through API | [link](https://arxiv.org/abs/2507.06261) |
| [Reka Flash 3](models/2025.md#reka-flash-3) | Reka AI | 2025-03-11 | 21B | Open, Apache 2.0 | [link](https://huggingface.co/RekaAI/reka-flash-3) |
| [Phi-4-mini](models/2025.md#phi-4-mini) | Microsoft | 2025-03-03 | 3.8B (Phi-4-multimodal 5.6B) | Open, MIT license | [link](https://arxiv.org/abs/2503.01743) |
| [Moonlight](models/2025.md#moonlight) | Moonshot AI | 2025-02-24 | 16B total, 3B activated | Open, MIT license | [link](https://arxiv.org/abs/2502.16982) |
| [Qwen2.5-VL](models/2025.md#qwen25-vl) | Alibaba Cloud | 2025-02-19 | 3B, 7B, 32B, 72B | Qwen License (72B), Qwen Research License (3B), Apache 2.0 (7B and 32B) | [link](https://arxiv.org/abs/2502.13923) |
| [LLaDA](models/2025.md#llada) | Renmin University of China, and Ant Group | 2025-02-14 | 1B, 8B | Open, MIT license | [link](https://arxiv.org/abs/2502.09992) |
| [SmolLM2](models/2025.md#smollm2) | Huggingface | 2025-02-04 | 135M, 360M, 1.7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2502.02737) |
| [DeepSeek-R1](models/2025.md#deepseek-r1) | DeepSeek-AI | 2025-01-22 | 671B total, 37B activated per token | Open, MIT license | [link](https://arxiv.org/abs/2501.12948) |
| [Kimi k1.5](models/2025.md#kimi-k15) | Moonshot AI | 2025-01-22 |  | Closed source | [link](https://arxiv.org/abs/2501.12599) |
| [MiniMax-01](models/2025.md#minimax-01) | MiniMax | 2025-01-14 | 456B total, 45.9B activated | MiniMax Model Agreement | [link](https://arxiv.org/abs/2501.08313) |

### 2024

Full descriptions: [models/2024.md](models/2024.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [OLMo 2](models/2024.md#olmo-2) | Allen Institute for AI | 2024-12-31 | 7B, 13B, 32B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2501.00656) |
| [DeepSeek-V3](models/2024.md#deepseek-v3) | DeepSeek-AI | 2024-12-27 | 671B total, 37B activated per token | MIT (code), DeepSeek Model License (weights) | [link](https://arxiv.org/abs/2412.19437) |
| [o1](models/2024.md#o1) | OpenAI | 2024-12-21 |  | Closed source, accessible through API | [link](https://arxiv.org/abs/2412.16720) |
| [Qwen2.5](models/2024.md#qwen25) | Alibaba Cloud | 2024-12-19 | 0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B | Apache 2.0 (3B and 72B: Qwen License) | [link](https://arxiv.org/abs/2412.15115) |
| [ModernBERT](models/2024.md#modernbert) | Answer.AI, and LightOn | 2024-12-18 | 149M, 395M | Open, Apache 2.0 | [link](https://arxiv.org/abs/2412.13663) |
| [Phi-4](models/2024.md#phi-4) | Microsoft | 2024-12-12 | 14B | Open, MIT license | [link](https://arxiv.org/abs/2412.08905) |
| [Llama 3.3](models/2024.md#llama-33) | Meta AI | 2024-12-06 | 70B | Llama 3.3 Community License Agreement | [link](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) |
| [Aya Expanse](models/2024.md#aya-expanse) | Cohere | 2024-12-05 | 8B, 32B | Limited, non-commercial license CC-BY-NC-4.0 | [link](https://arxiv.org/abs/2412.04261) |
| [Amazon Nova](models/2024.md#amazon-nova) | Amazon | 2024-12-03 |  | Closed source | [link](https://arxiv.org/abs/2506.12103) |
| [Yi-Lightning](models/2024.md#yi-lightning) | 01.AI | 2024-12-02 |  | Closed source, accessible through API | [link](https://arxiv.org/abs/2412.01253) |
| [Tulu 3](models/2024.md#tulu-3) | Allen Institute for AI | 2024-11-22 | 8B, 70B, 405B | Llama 3.1 Community License | [link](https://arxiv.org/abs/2411.15124) |
| [Hymba](models/2024.md#hymba) | NVidia | 2024-11-20 | 125M, 350M, 1.5B | NVIDIA Open Model License | [link](https://arxiv.org/abs/2411.13676) |
| [OpenCoder](models/2024.md#opencoder) | INF, and M-A-P | 2024-11-07 | 1.5B, 8B | INF License | [link](https://arxiv.org/abs/2411.04905) |
| [Hunyuan-Large](models/2024.md#hunyuan-large) | Tencent | 2024-11-04 | 389B total, 52B activated | Tencent Hunyuan License | [link](https://arxiv.org/abs/2411.02265) |
| [Pixtral 12B](models/2024.md#pixtral-12b) | Mistral AI | 2024-10-09 | 12B decoder plus 400M vision encoder | Open, Apache 2.0 | [link](https://arxiv.org/abs/2410.07073) |
| [Falcon Mamba](models/2024.md#falcon-mamba) | Technology Innovation Institute | 2024-10-07 | 7B | TII Falcon Mamba 7B License (based on Apache 2.0) | [link](https://arxiv.org/abs/2410.05355) |
| [Molmo](models/2024.md#molmo) | Allen Institute for AI | 2024-09-25 | 1B activated (MolmoE), 7B, 72B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2409.17146) |
| [Qwen2.5-Coder](models/2024.md#qwen25-coder) | Alibaba Cloud | 2024-09-18 | 0.5B, 1.5B, 3B, 7B, 14B, 32B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2409.12186) |
| [Qwen2.5-Math](models/2024.md#qwen25-math) | Alibaba Cloud | 2024-09-18 | 1.5B, 7B, 72B | Apache 2.0 (1.5B, 7B), Qwen License (72B) | [link](https://arxiv.org/abs/2409.12122) |
| [OLMoE](models/2024.md#olmoe) | Allen Institute for AI | 2024-09-03 | 6.9B total, 1.3B active | Open, Apache 2.0 | [link](https://arxiv.org/abs/2409.02060) |
| [Jamba-1.5](models/2024.md#jamba-15) | AI21 | 2024-08-22 | Jamba-1.5-Large: 398B total, 94B active; Jamba-1.5-Mini: 12B active | Jamba Open Model License | [link](https://arxiv.org/abs/2408.12570) |
| [Hermes 3](models/2024.md#hermes-3) | Nous Research | 2024-08-15 | 8B, 70B, 405B | Llama 3 Community License Agreement | [link](https://arxiv.org/abs/2408.11857) |
| [Grok-2](models/2024.md#grok-2) | xAI | 2024-08-13 | About 270B | Grok 2 Community License Agreement | [link](https://huggingface.co/xai-org/grok-2) |
| [EXAONE 3.0](models/2024.md#exaone-30) | LG AI Research | 2024-08-07 | 7.8B | EXAONE AI Model License (non-commercial) | [link](https://arxiv.org/abs/2408.03541) |
| [Llama 3](models/2024.md#llama-3) | Meta AI | 2024-07-31 | 8B, 70B, 405B | Llama 3.1 Community License | [link](https://arxiv.org/abs/2407.21783) |
| [Gemma 2](models/2024.md#gemma-2) | Google DeepMind | 2024-07-31 | 2B, 9B, 27B | Gemma Terms of Use | [link](https://arxiv.org/abs/2408.00118) |
| [Apple Foundation Model (AFM)](models/2024.md#apple-foundation-model-afm) | Apple | 2024-07-29 | AFM-on-device: about 3B (AFM-server not disclosed) | Closed source | [link](https://arxiv.org/abs/2407.21075) |
| [Qwen2](models/2024.md#qwen2) | Alibaba Cloud | 2024-07-15 | 0.5B, 1.5B, 7B, 72B, and 57B-A14B (MoE) | Apache 2.0 (72B: Tongyi Qianwen License) | [link](https://arxiv.org/abs/2407.10671) |
| [PaliGemma](models/2024.md#paligemma) | Google DeepMind | 2024-07-10 | 3B | Gemma Terms of Use | [link](https://arxiv.org/abs/2407.07726) |
| [GLM-4](models/2024.md#glm-4) | Zhipu AI | 2024-06-18 | GLM-4-9B (larger GLM-4 sizes not disclosed) | GLM-4 License | [link](https://arxiv.org/abs/2406.12793) |
| [Nemotron-4 340B](models/2024.md#nemotron-4-340b) | NVidia | 2024-06-17 | 340B | NVIDIA Open Model License | [link](https://arxiv.org/abs/2406.11704) |
| [DeepSeek-Coder-V2](models/2024.md#deepseek-coder-v2) | DeepSeek-AI | 2024-06-17 | 16B (2.4B active), 236B (21B active) | MIT (code), DeepSeek Model License (weights) | [link](https://arxiv.org/abs/2406.11931) |
| [CodeGemma](models/2024.md#codegemma) | Google DeepMind | 2024-06-17 | 2B, 7B | Gemma Terms of Use | [link](https://arxiv.org/abs/2406.11409) |
| [Index-1.9B](models/2024.md#index-19b) | Bilibili | 2024-06-13 | 1.9B | Apache 2.0 (code), Index-1.9B Model License (weights) | [link](https://arxiv.org/abs/2607.09885) |
| [Mamba-2](models/2024.md#mamba-2) | Carnegie Mellon University, and Princeton University | 2024-05-31 | 130M, 370M, 780M, 1.3B, 2.7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2405.21060) |
| [Zamba](models/2024.md#zamba) | Zyphra | 2024-05-26 | 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2405.16712) |
| [Aya 23](models/2024.md#aya-23) | Cohere | 2024-05-23 | 8B, 35B | CC BY-NC 4.0 | [link](https://arxiv.org/abs/2405.15032) |
| [Chameleon](models/2024.md#chameleon) | Meta AI | 2024-05-16 | 7B, 34B | Chameleon Research License | [link](https://arxiv.org/abs/2405.09818) |
| [GPT-4o](models/2024.md#gpt-4o) | OpenAI | 2024-05-13 |  | Closed source, accessible through API | [link](https://arxiv.org/abs/2410.21276) |
| [DeepSeek-V2](models/2024.md#deepseek-v2) | DeepSeek-AI | 2024-05-07 | 236B total, 21B activated per token | MIT (code), DeepSeek Model License (weights) | [link](https://arxiv.org/abs/2405.04434) |
| [Granite Code](models/2024.md#granite-code) | IBM | 2024-05-07 | 3B, 8B, 20B, 34B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2405.04324) |
| [Phi-3](models/2024.md#phi-3) | Microsoft | 2024-04-22 | 3.8B (mini), 7B (small), 14B (medium) | Open, MIT license | [link](https://arxiv.org/abs/2404.14219) |
| [OpenELM](models/2024.md#openelm) | Apple | 2024-04-22 | 270M, 450M, 1.1B, 3B | Apple Sample Code License | [link](https://arxiv.org/abs/2404.14619) |
| [RecurrentGemma](models/2024.md#recurrentgemma) | Google DeepMind | 2024-04-11 | 2B, 9B | Gemma Terms of Use | [link](https://arxiv.org/abs/2404.07839) |
| [MiniCPM](models/2024.md#minicpm) | Tsinghua University, and ModelBest | 2024-04-09 | 1.2B, 2.4B (non-embedding) | Apache 2.0 (code), MiniCPM Model License (weights) | [link](https://arxiv.org/abs/2404.06395) |
| [RWKV Eagle and Finch](models/2024.md#rwkv-eagle-and-finch) | RWKV Project | 2024-04-08 | Eagle: 0.46B to 7.5B; Finch: 1.6B, 3.1B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2404.05892) |
| [Jamba](models/2024.md#jamba) | AI21 | 2024-03-28 | 52B total, 12B active | Open, Apache 2.0 | [link](https://arxiv.org/abs/2403.19887) |
| [InternLM2](models/2024.md#internlm2) | Shanghai AI Laboratory | 2024-03-26 | 1.8B, 7B, 20B | Apache 2.0 (code); weights free for research and, on application, commercial use | [link](https://arxiv.org/abs/2403.17297) |
| [Grok-1](models/2024.md#grok-1) | xAI | 2024-03-17 | 314B | Open, Apache 2.0 | [link](https://huggingface.co/xai-org/grok-1) |
| [Gemma](models/2024.md#gemma) | Google DeepMind | 2024-03-13 | 2B, 7B | Gemma Terms of Use | [link](https://arxiv.org/abs/2403.08295) |
| [Gemini 1.5](models/2024.md#gemini-15) | Google DeepMind | 2024-03-08 |  | Closed source, accessible through API | [link](https://arxiv.org/abs/2403.05530) |
| [Yi](models/2024.md#yi) | 01.AI | 2024-03-07 | 6B, 34B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2403.04652) |
| [SaulLM-7B](models/2024.md#saullm-7b) | Equall.ai | 2024-03-06 | 7B | Open, MIT license | [link](https://arxiv.org/abs/2403.03883) |
| [Claude 3](models/2024.md#claude-3) | Anthropic | 2024-03-04 |  | Closed source | [link](https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf) |
| [StarCoder 2](models/2024.md#starcoder-2) | BigCode Project | 2024-02-29 | 3B, 7B, 15B | BigCode OpenRAIL-M | [link](https://arxiv.org/abs/2402.19173) |
| [Griffin](models/2024.md#griffin) | Google DeepMind | 2024-02-29 | Up to 14B | Gemma Terms of Use (RecurrentGemma weights) | [link](https://arxiv.org/abs/2402.19427) |
| [Stable LM 2 1.6B](models/2024.md#stable-lm-2-16b) | Stability AI | 2024-02-27 | 1.6B | Open non-commercial license (Stability AI) | [link](https://arxiv.org/abs/2402.17834) |
| [MobileLLM](models/2024.md#mobilellm) | Meta AI | 2024-02-22 | 125M, 350M (later 600M, 1B, 1.5B) | FAIR Noncommercial Research License | [link](https://arxiv.org/abs/2402.14905) |
| [Aya 101](models/2024.md#aya-101) | Cohere | 2024-02-12 | 13B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2402.07827) |
| [DeepSeekMath](models/2024.md#deepseekmath) | DeepSeek-AI | 2024-02-05 | 7B | MIT (code), DeepSeek Model License (weights) | [link](https://arxiv.org/abs/2402.03300) |
| [OLMo](models/2024.md#olmo) | Allen Institute for AI | 2024-02-01 | 1B, 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2402.00838) |
| [DeepSeekMoE](models/2024.md#deepseekmoe) | DeepSeek-AI | 2024-01-11 | 2B, 16B (2.8B activated), 145B (preliminary) | MIT (code), DeepSeek Model License (weights) | [link](https://arxiv.org/abs/2401.06066) |
| [Mixtral 8x7B](models/2024.md#mixtral-8x7b) | Mistral AI | 2024-01-08 | 47B total, 13B active per token | Open, Apache 2.0 | [link](https://arxiv.org/abs/2401.04088) |
| [DeepSeek LLM](models/2024.md#deepseek-llm) | DeepSeek-AI | 2024-01-05 | 7B, 67B | MIT (code), DeepSeek Model License (weights) | [link](https://arxiv.org/abs/2401.02954) |
| [TinyLlama](models/2024.md#tinyllama) | Singapore University of Technology and Design | 2024-01-04 | 1.1B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2401.02385) |

### 2023

Full descriptions: [models/2023.md](models/2023.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [SOLAR 10.7B](models/2023.md#solar-107b) | Upstage | 2023-12-23 | 10.7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2312.15166) |
| [Gemini 1.0](models/2023.md#gemini-10) | Google DeepMind | 2023-12-19 | Nano-1: 1.8B, Nano-2: 3.25B (Ultra and Pro not disclosed) | Closed source, accessible through API | [link](https://arxiv.org/abs/2312.11805) |
| [Amber and CrystalCoder](models/2023.md#amber-and-crystalcoder) | LLM360 | 2023-12-11 | 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2312.06550) |
| [Mamba](models/2023.md#mamba) | Carnegie Mellon University, and Princeton University | 2023-12-01 | 130M, 370M, 790M, 1.4B, 2.8B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2312.00752) |
| [Falcon 180B](models/2023.md#falcon-180b) | Technology Innovation Institute | 2023-11-28 | 7B, 40B, 180B | Falcon-180B TII License (Falcon 7B and 40B: Apache 2.0) | [link](https://arxiv.org/abs/2311.16867) |
| [Meditron](models/2023.md#meditron) | EPFL | 2023-11-27 | 7B, 70B | Llama 2 Community License Agreement | [link](https://arxiv.org/abs/2311.16079) |
| [Orca 2](models/2023.md#orca-2) | Microsoft | 2023-11-18 | 7B, 13B | Microsoft Research License | [link](https://arxiv.org/abs/2311.11045) |
| [DeepSeek-Coder](models/2023.md#deepseek-coder) | DeepSeek-AI | 2023-11-02 | 1.3B, 6.7B, 33B | DeepSeek License (commercial use permitted) | [link](https://arxiv.org/abs/2401.14196) |
| [Zephyr](models/2023.md#zephyr) | Huggingface | 2023-10-25 | 7B | Open, MIT license | [link](https://arxiv.org/abs/2310.16944) |
| [Llemma](models/2023.md#llemma) | EleutherAI | 2023-10-16 | 7B, 34B | Llama 2 Community License Agreement | [link](https://arxiv.org/abs/2310.10631) |
| [Mistral 7B](models/2023.md#mistral-7b) | Mistral AI | 2023-10-10 | 7B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2310.06825) |
| [Qwen](models/2023.md#qwen) | Alibaba Cloud | 2023-09-28 | 1.8B, 7B, 14B | Tongyi Qianwen License | [link](https://arxiv.org/abs/2309.16609) |
| [Baichuan 2](models/2023.md#baichuan-2) | Baichuan Inc. | 2023-09-19 | 7B, 13B | Baichuan 2 Community License (commercial use requires a free licence) | [link](https://arxiv.org/abs/2309.10305) |
| [phi-1.5](models/2023.md#phi-15) | Microsoft | 2023-09-11 | 1.3B | Open, MIT license | [link](https://arxiv.org/abs/2309.05463) |
| [JAIS](models/2023.md#jais) | Cerebras, Mohamed bin Zayed University of Artificial Intelligence, and Inception | 2023-08-30 | 1.3B, 6.7B, and 13B | Apache 2.0 | [link](https://orkg.org/paper/R609266) |
| [Code Llama](models/2023.md#code-llama) | Meta AI | 2023-08-24 | 7B, 13B, 34B, 70B | Llama 2 Community License | [link](https://arxiv.org/abs/2308.12950) |
| [Qwen-VL](models/2023.md#qwen-vl) | Alibaba Cloud | 2023-08-24 | 9.6B | Tongyi Qianwen License | [link](https://arxiv.org/abs/2308.12966) |
| [Llama 2](models/2023.md#llama-2) | Meta AI | 2023-07-18 | 7B, 13B, 34B, 70B | Llama 2 Community License Agreement | [link](https://orkg.org/paper/R602332) |
| [OpenLLaMA v2](models/2023.md#openllama-v2) | Berkeley AI Research | 2023-07-16 | 3B, 7B | Apache 2.0 | [link](https://orkg.org/paper/R603838/R603840) |
| [MPT-30B](models/2023.md#mpt-30b) | MosaicML | 2023-06-22 | 30B | Apache 2.0 | [link](https://orkg.org/paper/R602501) |
| [phi-1](models/2023.md#phi-1) | Microsoft | 2023-06-20 | 350M, 1.3B | Open, MIT license | [link](https://arxiv.org/abs/2306.11644) |
| [OpenLLaMA v1](models/2023.md#openllama-v1) | Berkeley AI Research | 2023-06-16 | 3B, 7B, 13B | Apache 2.0 | [link](https://orkg.org/paper/R603838/R603839) |
| [WizardCoder](models/2023.md#wizardcoder) | Microsoft | 2023-06-14 | 1B, 3B, 7B, 13B, 15B, and 34B | Non-commercial license | [link](https://orkg.org/paper/R609227) |
| [Orca](models/2023.md#orca) | Microsoft | 2023-06-05 | 13B | Non-commercial license | [link](https://orkg.org/paper/R609298) |
| [Falcon](models/2023.md#falcon) | Technology Innovation Institute | 2023-05-25 | 7B, 40B | Apache 2.0 | [link](https://orkg.org/paper/R602339/R602340) |
| [PaLM 2](models/2023.md#palm-2) | Google | 2023-05-17 |  | Closed source | [link](https://arxiv.org/abs/2305.10403) |
| [StarCoder](models/2023.md#starcoder) | BigCode Project | 2023-05-09 | 15.5B | OpenRAIL-M license | [link](https://orkg.org/paper/R609229) |
| [MPT-7B](models/2023.md#mpt-7b) | MosaicML | 2023-05-05 | 7B | Apache 2.0 | [link](https://orkg.org/paper/R602349) |
| [WizardLM](models/2023.md#wizardlm) | Microsoft | 2023-04-24 | 7B | Non-commercial license | [link](https://orkg.org/paper/R609231) |
| [WizardMath](models/2023.md#wizardmath) | Microsoft | 2023-04-24 | 7B, 13B, and 70B | Non-commercial license | [link](https://orkg.org/paper/R609258) |
| [LLaVA](models/2023.md#llava) | University of Wisconsin-Madison, Microsoft Research, and Columbia University | 2023-04-17 | 7B, 13B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2304.08485) |
| [Cerebras-GPT](models/2023.md#cerebras-gpt) | Cerebras | 2023-04-06 | 111M, 256M, 590M, 1.3B, 2.7B, 6.7B, 13B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2304.03208) |
| [Vicuna](models/2023.md#vicuna) | Large Model Systems Organization | 2023-03-30 | 7B, 13B, 33B | Non-commercial license | [link](https://orkg.org/paper/R602383) |
| [BloombergGPT](models/2023.md#bloomberggpt) | Bloomberg, and Johns Hopkins University | 2023-03-30 | 50B | Closed source | [link](https://arxiv.org/abs/2303.17564) |
| [GPT-4](models/2023.md#gpt-4) | OpenAI | 2023-03-14 | 170T | Closed source, accessible through API | [link](https://orkg.org/paper/R603883) |
| [Pythia](models/2023.md#pythia) | EleutherAI | 2023-03-13 | 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B | Apache 2.0 | [link](https://orkg.org/paper/R595113) |
| [Alpaca](models/2023.md#alpaca) | Stanford University | 2023-03-01 | 7B, 13B, 33B, 65B | Limited, non-commercial license CC-BY-NC-SA-4.0 | [link](https://orkg.org/paper/R595000) |
| [LLaMA](models/2023.md#llama) | Meta AI | 2023-02-27 | 6.7B, 13.0B, 32.5B, and 65.2B | Limited, Non-commercial bespoke license | [link](https://orkg.org/paper/R372832/R372839) |

### 2022

Full descriptions: [models/2022.md](models/2022.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [E5](models/2022.md#e5) | Microsoft | 2022-12-01 | 300M | Open, MIT license | [link](https://orkg.org/paper/R595021) |
| [InstructOR](models/2022.md#instructor) | Meta AI, University of Washington, and University of Hong Kong | 2022-12-01 | 330M | Open, Apache 2.0 | [link](https://orkg.org/paper/R595052) |
| [ChatGPT](models/2022.md#chatgpt) | OpenAI | 2022-11-30 | 175B | Closed source, accessible through API | [link](https://orkg.org/paper/R606142) |
| [Flan-T5](models/2022.md#flan-t5) | Google | 2022-11-01 | 80M (Flan-T5-Small), 250M (Flan-T5-Base), 780M (FLan-T5-Large), 3B (Flan-T5-XL), and 11B (Flan-T5-XXL). | Apache 2.0 | [link](https://orkg.org/paper/R375926/R375931) |
| [Flan-PaLM](models/2022.md#flan-palm) | Google | 2022-11-01 | 8B, 62B, 540B | closed source | [link](https://orkg.org/paper/R375926/R595030) |
| [Galactica](models/2022.md#galactica) | Meta AI | 2022-11-01 | mini: 125M, base: 1.3B, standard: 6.7B, large: 30B, huge: 120B | Limited, non-commerical CC BY-NC 4.0 license | [link](https://orkg.org/paper/R595034) |
| [GLM-130B](models/2022.md#glm-130b) | Tsinghua University, and Zhipu AI | 2022-10-05 | 130B | Apache 2.0 (code), GLM-130B Model License (weights) | [link](https://arxiv.org/abs/2210.02414) |
| [Sparrow](models/2022.md#sparrow) | Deepmind | 2022-09-01 | 70B | closed source | [link](https://orkg.org/paper/R370983) |
| [BlenderBot 3](models/2022.md#blenderbot-3) | Facebook | 2022-08-01 | 3B, 30B and 175B | Limited, non-commercial, research only | [link](https://orkg.org/paper/R370981) |
| [AlexaTM 20B](models/2022.md#alexatm-20b) | Amazon | 2022-08-01 | 20B | Limited, non-commercial | [link](https://orkg.org/paper/R594025) |
| [BLOOM](models/2022.md#bloom) | Huggingface, and Big Science | 2022-07-01 | 560m, 1.1B, 1.7B, 3B, 7.1B, and 176B | Open, but need to follow restrictions in Attachment A, BigScience RAIL License v1.0 | [link](https://orkg.org/paper/R370980/R370989) |
| [Imagen](models/2022.md#imagen) | Google | 2022-06-01 | 2B | closed source | [link](https://orkg.org/paper/R370975/R370976) |
| [Minerva](models/2022.md#minerva) | Google | 2022-06-01 | 540B | closed source | [link](https://orkg.org/paper/R370978) |
| [Godel](models/2022.md#godel) | Microsoft | 2022-06-01 | 220M (base), 770M (large), and 175B (XL) | MIT License | [link](https://orkg.org/paper/R371152) |
| [Global Context ViT](models/2022.md#global-context-vit) | NVidia | 2022-06-01 | 90M | Limited, non-commercial license CC-BY-NC-SA-4.0 | [link](https://orkg.org/paper/R370971) |
| [UL2](models/2022.md#ul2) | Google | 2022-05-01 | 20B | Open, Apache 2.0 | [link](https://orkg.org/paper/R595146) |
| [Gato](models/2022.md#gato) | Deepmind | 2022-05-01 | 79M, 364M, and 1.18B | closed source | [link](https://orkg.org/paper/R370965/R370967) |
| [OPT](models/2022.md#opt) | Facebook | 2022-05-01 | 125M, 350M, 1.3B, 2.7B, 6.7B, 13B, 30B, 66B, and 175B | MIT license | [link](https://orkg.org/paper/R370968/R370969) |
| [DALL-E 2](models/2022.md#dall-e-2) | OpenAI | 2022-04-01 | 3.5B | Closed source, accessible through API | [link](https://orkg.org/paper/R370957/R370958) |
| [PaLM](models/2022.md#palm) | Google | 2022-04-01 | 8B, 62B, and 540B | closed source | [link](https://orkg.org/paper/R370963/R370964) |
| [Flamingo](models/2022.md#flamingo) | Deepmind | 2022-04-01 | 80B (largest) | closed source | [link](https://orkg.org/paper/R370960/R370961) |
| [GPT-NeoX-20B](models/2022.md#gpt-neox-20b) | EleutherAI | 2022-04-01 | 20B | Apache 2.0 | [link](https://orkg.org/paper/R320520/R370962) |
| [CodeGen](models/2022.md#codegen) | Salesforce | 2022-03-25 | 350M, 2.7B, 6.1B, 16.1B | Apache 2.0 (code), BSD 3-Clause (weights) | [link](https://arxiv.org/abs/2203.13474) |
| [Chinchilla](models/2022.md#chinchilla) | Deepmind | 2022-03-01 | 70B | closed source | [link](https://orkg.org/paper/R370944/R370945) |
| [GopherCite](models/2022.md#gophercite) | Deepmind | 2022-03-01 | 280B | closed source | [link](https://orkg.org/paper/R370951) |
| [SeeKer](models/2022.md#seeker) | Facebook | 2022-03-01 | SeeKeR Dialogue: 400M, 3B; SeeKeR LM: 365M, 762M, 1.5B, R2C2 BlenderBot: 400M, 3B | the code is open sourced | [link](https://orkg.org/paper/R370953) |
| [DQ-BART](models/2022.md#dq-bart) | Amazon | 2022-03-01 | Up to 30x reduction in parameters compared to standard BART | Open, Apache 2.0 | [link](https://orkg.org/paper/R370947) |
| [GLM](models/2022.md#glm) | Tsinghua University | 2022-03-01 | Base = 110M, Large = 335M, and also 2B, 10B, 130B | Open, MIT license | [link](https://orkg.org/paper/R595041) |
| [T0](models/2022.md#t0) | BigScience | 2022-03-01 | T0-3B: 3 billion, T0, T0p, T0pp: 11 billion | Open, Apache 2.0 | [link](https://orkg.org/paper/R595140) |
| [FLAN](models/2022.md#flan) | Google | 2022-02-08 | 137B | Apache 2.0 | [link](https://orkg.org/paper/R376011) |
| [InstructGPT](models/2022.md#instructgpt) | OpenAI | 2022-01-01 | Same as GPT3 | Closed source, accessible through API | [link](https://orkg.org/paper/R370985/R370986) |
| [LAMDA](models/2022.md#lamda) | Google | 2022-01-01 | 137B | closed source | [link](https://orkg.org/paper/R370942) |
| [CM3](models/2022.md#cm3) | Facebook | 2022-01-01 | 125M (small), 800M (small), 2.7B (medium) and 13B (large) | N/A | [link](https://orkg.org/paper/R370939) |

### 2021

Full descriptions: [models/2021.md](models/2021.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [GLIDE](models/2021.md#glide) | OpenAI | 2021-12-01 | 3.5B diffusion model (2.3B for visual encoding, 1.2B for textual) + 1.5B for model for upsampling | Open, MIT license | [link](https://orkg.org/paper/R370931/R370932) |
| [GLaM](models/2021.md#glam) | Google | 2021-12-01 | 1.2T across 64 experts, but only 96B get activated for inference | closed source | [link](https://orkg.org/paper/R370929/R370930) |
| [Gopher](models/2021.md#gopher) | Deepmind | 2021-12-01 | 44M, 117M, 417M, 1.4B, 7.1B, and 280B | closed source | [link](https://orkg.org/paper/R370933) |
| [Anthropic Assistant](models/2021.md#anthropic-assistant) | Anthropic | 2021-12-01 | 13M, 42M, 197M, 810M, 2.7B, 13B, and 52B | N/A | [link](https://orkg.org/paper/R370926) |
| [StableDiffusion](models/2021.md#stablediffusion) | EleutherAI, Stability.ai, and LMU Munich | 2021-12-01 | 890M (although there are different, smaller, variants) | open, CreativeML Open RAIL++-M License | [link](https://orkg.org/paper/R370936) |
| [Megatron-Turing NLG](models/2021.md#megatron-turing-nlg) | NVidia | 2021-10-01 | 530B | Limited, Non-commercial usage | [link](https://orkg.org/paper/R370987/R370988) |
| [Jurassic-1](models/2021.md#jurassic-1) | AI21 | 2021-09-01 | 178B (Jumbo), 17B (Grande), 7.5B (Large) | Closed source, accessible through API | [link](https://orkg.org/paper/R370924) |
| [HTLM](models/2021.md#htlm) | Facebook | 2021-07-01 | 400M | N/A | [link](https://orkg.org/paper/R370922/R370923) |
| [Decision Transformers](models/2021.md#decision-transformers) | Facebook, Google, and UC Berkeley | 2021-06-01 | Same as GPT | Open, MIT license | [link](https://orkg.org/paper/R370914/R370915) |
| [Trajectory Transformers](models/2021.md#trajectory-transformers) | UC Berkeley | 2021-06-01 | Smaller architecture than GPT | Open, MIT license | [link](https://orkg.org/paper/R370916) |
| [GPT-J](models/2021.md#gpt-j) | EleutherAI | 2021-05-01 | 6B | Apache 2.0 | [link](https://orkg.org/paper/R595049) |
| [Swin Transformer](models/2021.md#swin-transformer) | Microsoft | 2021-03-01 | Swin-Tiny (29M), Swin-Small (50M), Swin-Base (88M), and Swin-Large (197M) | Open, MIT license | [link](https://orkg.org/paper/R370912) |
| [GPT-Neo](models/2021.md#gpt-neo) | EleutherAI | 2021-03-01 | 125M, 350M, 1.3B, and 2.7B | Open, MIT license | [link](https://orkg.org/paper/R370909) |
| [CLIP](models/2021.md#clip) | OpenAI | 2021-02-01 |  | Open, MIT license | [link](https://orkg.org/paper/R370907/R370908) |
| [DALL-E](models/2021.md#dall-e) | OpenAI | 2021-01-01 | 12B | N/A | [link](https://orkg.org/paper/R370903/R370904) |
| [Switch](models/2021.md#switch) | Google | 2021-01-01 | 1T | Open, Apache 2.0 | [link](https://orkg.org/paper/R216396/R370905) |

### 2020

Full descriptions: [models/2020.md](models/2020.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [mT5](models/2020.md#mt5) | Google | 2020-10-22 | 300M, 580M, 1.2B, 3.7B, 13B | Open, Apache 2.0 | [link](https://arxiv.org/abs/2010.11934) |
| [ViT](models/2020.md#vit) | Google | 2020-10-01 | 86M(Base) to 632M (Huge) | N/A | [link](https://orkg.org/paper/R370901/R370902) |
| [Big Bird](models/2020.md#big-bird) | Google | 2020-07-01 | Depends on the overall architecture | Open, Apache 2.0 | [link](https://orkg.org/paper/R370899/R370900) |
| [DeBERTa](models/2020.md#deberta) | Microsoft | 2020-06-01 | 100M (Base), 350M (Large), 700M (X-large), and 1.5B (XX-large) | Open, MIT license | [link](https://orkg.org/paper/R595016) |
| [GPT-3](models/2020.md#gpt-3) | OpenAI | 2020-05-01 | 125M, 350M, 774M, 1.3B, 2.7B, 6.7B, 13B, 175B | closed source | [link](https://orkg.org/paper/R370897/R370898) |
| [ELECTRA](models/2020.md#electra) | Google, and Stanford | 2020-03-01 | Small = 14M, Base = 110M, Large = 335M | Open, Apache 2.0 | [link](https://orkg.org/paper/R370890/R370891) |
| [Megatron](models/2020.md#megatron) | NVidia | 2020-03-01 | 8.3B (GPT-like), 3.9B (BERT-like) | Limited, Non-commercial usage | [link](https://orkg.org/paper/R370895/R370896) |
| [mBART](models/2020.md#mbart) | Facebook | 2020-01-01 | Same as BART | Open, MIT license | [link](https://orkg.org/paper/R370887) |

### 2019

Full descriptions: [models/2019.md](models/2019.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [Pegasus](models/2019.md#pegasus) | Google, and Imperial College London | 2019-12-01 | Base = 223M Large = 568M | N/A | [link](https://orkg.org/paper/R370884/R370885) |
| [T5](models/2019.md#t5) | Google | 2019-10-01 | 60M, 220M, 770M, 3B, and 11B | Apache 2.0 | [link](https://orkg.org/paper/R370878) |
| [BART](models/2019.md#bart) | Facebook | 2019-10-01 | Base = 140M, Large = 400M. In general, roughly 10% larger than BART for equivalent architectures | Open, Apache 2.0 | [link](https://orkg.org/paper/R370871/R370873) |
| [XLM-RoBERTa](models/2019.md#xlm-roberta) | Facebook | 2019-10-01 | Base = 270M Large = 550M |  | [link](https://orkg.org/paper/R370881) |
| [DialoGPT](models/2019.md#dialogpt) | Microsoft | 2019-10-01 | 117M, 345M and 762M | Open, MIT license | [link](https://orkg.org/paper/R370874) |
| [DistilBERT](models/2019.md#distilbert) | Huggingface | 2019-10-01 | 66M | Open, Apache 2.0 | [link](https://orkg.org/paper/R370876/R370877) |
| [ALBERT](models/2019.md#albert) | Google | 2019-09-01 | Base = 12M, Large = 18M, XLarge = 60M | Open, Apache 2.0 | [link](https://orkg.org/paper/R370867/R370868) |
| [CTRL](models/2019.md#ctrl) | Salesforce | 2019-09-01 | 1.63B | Open, BSD-3-Clause license | [link](https://orkg.org/paper/R370869) |
| [AlphaFold](models/2019.md#alphafold) | Deepmind | 2019-09-01 | b12M, Large = 18M, XLarge = 60M | Apache 2.0 | [link](https://orkg.org/paper/R370919) |
| [RoBERTa](models/2019.md#roberta) | Google, and University of Washington | 2019-07-01 | 125M Base, and 356M Large | N/A | [link](https://orkg.org/paper/R197288/R370866) |
| [XLNet](models/2019.md#xlnet) | Google, and CMU | 2019-05-01 | Base=117M, Large=360M | Open, MIT license | [link](https://orkg.org/paper/R130126/R370865) |
| [ERNIE](models/2019.md#ernie) | Pengcheng Lab, and Baidu | 2019-05-01 | Ernie-ViLG 2.0 = 10B, Ernie 3.0 Titan = 260B | closed source | [link](https://orkg.org/paper/R575541/R595026) |
| [GPT-2](models/2019.md#gpt-2) | OpenAI | 2019-02-01 | 124M, 355M, 774M, 1.5B | closed source | [link](https://orkg.org/paper/R370861/R370862) |
| [Transformer XL](models/2019.md#transformer-xl) | Google, and CMU | 2019-01-01 | 151M | N/A | [link](https://orkg.org/paper/R370542/R370546) |

### 2018

Full descriptions: [models/2018.md](models/2018.md)

| Model | Organization | Date | Parameters | License | Source |
|---|---|---|---|---|---|
| [BERT](models/2018.md#bert) | Google | 2018-10-01 | Base = 110M, Large = 340M | Open, Apache 2.0 | [link](https://orkg.org/paper/R370558) |
| [GPT-1](models/2018.md#gpt-1) | OpenAI | 2018-06-01 | 117M | closed source | [link](https://orkg.org/paper/R370535/R370538) |

## Organizations

Ordered by each organization's earliest model in the list.

- <a name="openai"></a>**OpenAI**: [GPT-1](models/2018.md#gpt-1), [GPT-2](models/2019.md#gpt-2), [GPT-3](models/2020.md#gpt-3), [DALL-E](models/2021.md#dall-e), [CLIP](models/2021.md#clip), [GLIDE](models/2021.md#glide), [InstructGPT](models/2022.md#instructgpt), [DALL-E 2](models/2022.md#dall-e-2), [ChatGPT](models/2022.md#chatgpt), [GPT-4](models/2023.md#gpt-4), [GPT-4o](models/2024.md#gpt-4o), [o1](models/2024.md#o1), [o3 and o4-mini](models/2025.md#o3-and-o4-mini), [GPT-5](models/2025.md#gpt-5), [gpt-oss](models/2025.md#gpt-oss)
- <a name="google"></a>**Google**: [BERT](models/2018.md#bert), [ALBERT](models/2019.md#albert), [T5](models/2019.md#t5), [Big Bird](models/2020.md#big-bird), [ViT](models/2020.md#vit), [mT5](models/2020.md#mt5), [Switch](models/2021.md#switch), [GLaM](models/2021.md#glam), [LAMDA](models/2022.md#lamda), [FLAN](models/2022.md#flan), [PaLM](models/2022.md#palm), [UL2](models/2022.md#ul2), [Imagen](models/2022.md#imagen), [Minerva](models/2022.md#minerva), [Flan-T5](models/2022.md#flan-t5), [Flan-PaLM](models/2022.md#flan-palm), [PaLM 2](models/2023.md#palm-2), [MedGemma](models/2025.md#medgemma), [MedGemma 2](models/2026.md#medgemma-2)
- <a name="google-and-cmu"></a>**Google, and CMU**: [Transformer XL](models/2019.md#transformer-xl), [XLNet](models/2019.md#xlnet)
- <a name="pengcheng-lab-and-baidu"></a>**Pengcheng Lab, and Baidu**: [ERNIE](models/2019.md#ernie)
- <a name="google-and-university-of-washington"></a>**Google, and University of Washington**: [RoBERTa](models/2019.md#roberta)
- <a name="salesforce"></a>**Salesforce**: [CTRL](models/2019.md#ctrl), [CodeGen](models/2022.md#codegen)
- <a name="deepmind"></a>**Deepmind**: [AlphaFold](models/2019.md#alphafold), [Gopher](models/2021.md#gopher), [Chinchilla](models/2022.md#chinchilla), [GopherCite](models/2022.md#gophercite), [Flamingo](models/2022.md#flamingo), [Gato](models/2022.md#gato), [Sparrow](models/2022.md#sparrow)
- <a name="facebook"></a>**Facebook**: [BART](models/2019.md#bart), [XLM-RoBERTa](models/2019.md#xlm-roberta), [mBART](models/2020.md#mbart), [HTLM](models/2021.md#htlm), [CM3](models/2022.md#cm3), [SeeKer](models/2022.md#seeker), [OPT](models/2022.md#opt), [BlenderBot 3](models/2022.md#blenderbot-3)
- <a name="microsoft"></a>**Microsoft**: [DialoGPT](models/2019.md#dialogpt), [DeBERTa](models/2020.md#deberta), [Swin Transformer](models/2021.md#swin-transformer), [Godel](models/2022.md#godel), [E5](models/2022.md#e5), [WizardLM](models/2023.md#wizardlm), [WizardMath](models/2023.md#wizardmath), [Orca](models/2023.md#orca), [WizardCoder](models/2023.md#wizardcoder), [phi-1](models/2023.md#phi-1), [phi-1.5](models/2023.md#phi-15), [Orca 2](models/2023.md#orca-2), [Phi-3](models/2024.md#phi-3), [Phi-4](models/2024.md#phi-4), [Phi-4-mini](models/2025.md#phi-4-mini), [BitNet b1.58 2B4T](models/2025.md#bitnet-b158-2b4t), [Phi-4-reasoning](models/2025.md#phi-4-reasoning), [Sigma-MoE-Tiny](models/2025.md#sigma-moe-tiny), [Aion 1.0 Instruct](models/2026.md#aion-10-instruct)
- <a name="huggingface"></a>**Huggingface**: [DistilBERT](models/2019.md#distilbert), [Zephyr](models/2023.md#zephyr), [SmolLM2](models/2025.md#smollm2), [SmolLM3](models/2025.md#smollm3)
- <a name="google-and-imperial-college-london"></a>**Google, and Imperial College London**: [Pegasus](models/2019.md#pegasus)
- <a name="google-and-stanford"></a>**Google, and Stanford**: [ELECTRA](models/2020.md#electra)
- <a name="nvidia"></a>**NVidia**: [Megatron](models/2020.md#megatron), [Megatron-Turing NLG](models/2021.md#megatron-turing-nlg), [Global Context ViT](models/2022.md#global-context-vit), [Nemotron-4 340B](models/2024.md#nemotron-4-340b), [Hymba](models/2024.md#hymba), [Nemotron-H](models/2025.md#nemotron-h), [Llama-Nemotron](models/2025.md#llama-nemotron), [Nemotron Nano 2](models/2025.md#nemotron-nano-2), [Nemotron 3 Nano](models/2025.md#nemotron-3-nano), [Nemotron 3 Ultra](models/2026.md#nemotron-3-ultra), [Nemotron 3.5 Super and Lightning](models/2026.md#nemotron-35-super-and-lightning), [Nemotron-Labs Cascade-3](models/2026.md#nemotron-labs-cascade-3)
- <a name="eleutherai"></a>**EleutherAI**: [GPT-Neo](models/2021.md#gpt-neo), [GPT-J](models/2021.md#gpt-j), [GPT-NeoX-20B](models/2022.md#gpt-neox-20b), [Pythia](models/2023.md#pythia), [Llemma](models/2023.md#llemma)
- <a name="facebook-google-and-uc-berkeley"></a>**Facebook, Google, and UC Berkeley**: [Decision Transformers](models/2021.md#decision-transformers)
- <a name="uc-berkeley"></a>**UC Berkeley**: [Trajectory Transformers](models/2021.md#trajectory-transformers)
- <a name="ai21"></a>**AI21**: [Jurassic-1](models/2021.md#jurassic-1), [Jamba](models/2024.md#jamba), [Jamba-1.5](models/2024.md#jamba-15), [Jamba2](models/2026.md#jamba2)
- <a name="anthropic"></a>**Anthropic**: [Anthropic Assistant](models/2021.md#anthropic-assistant), [Claude 3](models/2024.md#claude-3), [Claude Opus 4.5](models/2025.md#claude-opus-45)
- <a name="eleutherai-stabilityai-and-lmu-munich"></a>**EleutherAI, Stability.ai, and LMU Munich**: [StableDiffusion](models/2021.md#stablediffusion)
- <a name="amazon"></a>**Amazon**: [DQ-BART](models/2022.md#dq-bart), [AlexaTM 20B](models/2022.md#alexatm-20b), [Amazon Nova](models/2024.md#amazon-nova)
- <a name="tsinghua-university"></a>**Tsinghua University**: [GLM](models/2022.md#glm)
- <a name="bigscience"></a>**BigScience**: [T0](models/2022.md#t0)
- <a name="huggingface-and-big-science"></a>**Huggingface, and Big Science**: [BLOOM](models/2022.md#bloom)
- <a name="tsinghua-university-and-zhipu-ai"></a>**Tsinghua University, and Zhipu AI**: [GLM-130B](models/2022.md#glm-130b)
- <a name="meta-ai"></a>**Meta AI**: [Galactica](models/2022.md#galactica), [LLaMA](models/2023.md#llama), [Llama 2](models/2023.md#llama-2), [Code Llama](models/2023.md#code-llama), [MobileLLM](models/2024.md#mobilellm), [Chameleon](models/2024.md#chameleon), [Llama 3](models/2024.md#llama-3), [Llama 3.3](models/2024.md#llama-33), [Llama 4](models/2025.md#llama-4), [Muse Glimmer](models/2026.md#muse-glimmer)
- <a name="meta-ai-university-of-washington-and-university-of-hong-kong"></a>**Meta AI, University of Washington, and University of Hong Kong**: [InstructOR](models/2022.md#instructor)
- <a name="stanford-university"></a>**Stanford University**: [Alpaca](models/2023.md#alpaca)
- <a name="large-model-systems-organization"></a>**Large Model Systems Organization**: [Vicuna](models/2023.md#vicuna)
- <a name="bloomberg-and-johns-hopkins-university"></a>**Bloomberg, and Johns Hopkins University**: [BloombergGPT](models/2023.md#bloomberggpt)
- <a name="cerebras"></a>**Cerebras**: [Cerebras-GPT](models/2023.md#cerebras-gpt)
- <a name="university-of-wisconsin-madison-microsoft-research-and-columbia-university"></a>**University of Wisconsin-Madison, Microsoft Research, and Columbia University**: [LLaVA](models/2023.md#llava)
- <a name="mosaicml"></a>**MosaicML**: [MPT-7B](models/2023.md#mpt-7b), [MPT-30B](models/2023.md#mpt-30b)
- <a name="bigcode-project"></a>**BigCode Project**: [StarCoder](models/2023.md#starcoder), [StarCoder 2](models/2024.md#starcoder-2)
- <a name="technology-innovation-institute"></a>**Technology Innovation Institute**: [Falcon](models/2023.md#falcon), [Falcon 180B](models/2023.md#falcon-180b), [Falcon Mamba](models/2024.md#falcon-mamba), [Falcon-H1](models/2025.md#falcon-h1), [Falcon-H1R](models/2026.md#falcon-h1r)
- <a name="berkeley-ai-research"></a>**Berkeley AI Research**: [OpenLLaMA v1](models/2023.md#openllama-v1), [OpenLLaMA v2](models/2023.md#openllama-v2)
- <a name="alibaba-cloud"></a>**Alibaba Cloud**: [Qwen-VL](models/2023.md#qwen-vl), [Qwen](models/2023.md#qwen), [Qwen2](models/2024.md#qwen2), [Qwen2.5-Coder](models/2024.md#qwen25-coder), [Qwen2.5-Math](models/2024.md#qwen25-math), [Qwen2.5](models/2024.md#qwen25), [Qwen2.5-VL](models/2025.md#qwen25-vl), [Qwen2.5-Omni](models/2025.md#qwen25-omni), [Qwen3](models/2025.md#qwen3), [Qwen3-Next](models/2025.md#qwen3-next), [Qwen3-Omni](models/2025.md#qwen3-omni), [Qwen3-VL](models/2025.md#qwen3-vl), [Tongyi DeepResearch](models/2025.md#tongyi-deepresearch), [Qwen3.5](models/2026.md#qwen35), [Qwen3-Coder-Next](models/2026.md#qwen3-coder-next), [Qwen3.6](models/2026.md#qwen36), [Qwen3.5-Omni](models/2026.md#qwen35-omni), [Qwen3.8](models/2026.md#qwen38), [Qwen3.8-Flash-Next](models/2026.md#qwen38-flash-next), [Qwen4-35B-A3B](models/2026.md#qwen4-35b-a3b)
- <a name="cerebras-mohamed-bin-zayed-university-of-artificial-intelligence-and-inception"></a>**Cerebras, Mohamed bin Zayed University of Artificial Intelligence, and Inception**: [JAIS](models/2023.md#jais)
- <a name="baichuan-inc"></a>**Baichuan Inc.**: [Baichuan 2](models/2023.md#baichuan-2)
- <a name="mistral-ai"></a>**Mistral AI**: [Mistral 7B](models/2023.md#mistral-7b), [Mixtral 8x7B](models/2024.md#mixtral-8x7b), [Pixtral 12B](models/2024.md#pixtral-12b), [Magistral](models/2025.md#magistral), [Voxtral](models/2025.md#voxtral), [Ministral 3](models/2025.md#ministral-3), [Mistral Large 3](models/2025.md#mistral-large-3), [Devstral 2](models/2025.md#devstral-2), [Mistral Small 4](models/2026.md#mistral-small-4), [Mistral Medium 3.5](models/2026.md#mistral-medium-35), [Mistral Large 4](models/2026.md#mistral-large-4), [Mistral 5 Flash Preview](models/2026.md#mistral-5-flash-preview)
- <a name="deepseek-ai"></a>**DeepSeek-AI**: [DeepSeek-Coder](models/2023.md#deepseek-coder), [DeepSeek LLM](models/2024.md#deepseek-llm), [DeepSeekMoE](models/2024.md#deepseekmoe), [DeepSeekMath](models/2024.md#deepseekmath), [DeepSeek-V2](models/2024.md#deepseek-v2), [DeepSeek-Coder-V2](models/2024.md#deepseek-coder-v2), [DeepSeek-V3](models/2024.md#deepseek-v3), [DeepSeek-R1](models/2025.md#deepseek-r1), [DeepSeek-Prover-V2](models/2025.md#deepseek-prover-v2), [DeepSeekMath-V2](models/2025.md#deepseekmath-v2), [DeepSeek-V3.2](models/2025.md#deepseek-v32), [DeepSeek-V4](models/2026.md#deepseek-v4), [DeepSeek-V4.1-Flash](models/2026.md#deepseek-v41-flash)
- <a name="epfl"></a>**EPFL**: [Meditron](models/2023.md#meditron)
- <a name="carnegie-mellon-university-and-princeton-university"></a>**Carnegie Mellon University, and Princeton University**: [Mamba](models/2023.md#mamba), [Mamba-2](models/2024.md#mamba-2)
- <a name="llm360"></a>**LLM360**: [Amber and CrystalCoder](models/2023.md#amber-and-crystalcoder)
- <a name="google-deepmind"></a>**Google DeepMind**: [Gemini 1.0](models/2023.md#gemini-10), [Griffin](models/2024.md#griffin), [Gemini 1.5](models/2024.md#gemini-15), [Gemma](models/2024.md#gemma), [RecurrentGemma](models/2024.md#recurrentgemma), [CodeGemma](models/2024.md#codegemma), [PaliGemma](models/2024.md#paligemma), [Gemma 2](models/2024.md#gemma-2), [Gemma 3](models/2025.md#gemma-3), [Gemini 2.5](models/2025.md#gemini-25), [Gemma 3n](models/2025.md#gemma-3n), [Gemini 3 Pro](models/2025.md#gemini-3-pro), [Gemma 4](models/2026.md#gemma-4), [DiffusionGemma](models/2026.md#diffusiongemma)
- <a name="upstage"></a>**Upstage**: [SOLAR 10.7B](models/2023.md#solar-107b), [Solar Open](models/2026.md#solar-open), [Solar Open 2](models/2026.md#solar-open-2)
- <a name="singapore-university-of-technology-and-design"></a>**Singapore University of Technology and Design**: [TinyLlama](models/2024.md#tinyllama)
- <a name="allen-institute-for-ai"></a>**Allen Institute for AI**: [OLMo](models/2024.md#olmo), [OLMoE](models/2024.md#olmoe), [Molmo](models/2024.md#molmo), [Tulu 3](models/2024.md#tulu-3), [OLMo 2](models/2024.md#olmo-2), [Olmo 3](models/2025.md#olmo-3), [Olmo Hybrid](models/2026.md#olmo-hybrid), [Molmo 3](models/2026.md#molmo-3)
- <a name="cohere"></a>**Cohere**: [Aya 101](models/2024.md#aya-101), [Aya 23](models/2024.md#aya-23), [Aya Expanse](models/2024.md#aya-expanse), [Command A](models/2025.md#command-a), [Tiny Aya](models/2026.md#tiny-aya), [Command A+](models/2026.md#command-a), [North Mini Code](models/2026.md#north-mini-code)
- <a name="stability-ai"></a>**Stability AI**: [Stable LM 2 1.6B](models/2024.md#stable-lm-2-16b)
- <a name="equallai"></a>**Equall.ai**: [SaulLM-7B](models/2024.md#saullm-7b)
- <a name="01ai"></a>**01.AI**: [Yi](models/2024.md#yi), [Yi-Lightning](models/2024.md#yi-lightning)
- <a name="xai"></a>**xAI**: [Grok-1](models/2024.md#grok-1), [Grok-2](models/2024.md#grok-2), [Grok 4](models/2025.md#grok-4)
- <a name="shanghai-ai-laboratory"></a>**Shanghai AI Laboratory**: [InternLM2](models/2024.md#internlm2), [InternVL3](models/2025.md#internvl3), [Intern-S1](models/2025.md#intern-s1), [Intern-S2-Preview](models/2026.md#intern-s2-preview)
- <a name="rwkv-project"></a>**RWKV Project**: [RWKV Eagle and Finch](models/2024.md#rwkv-eagle-and-finch)
- <a name="tsinghua-university-and-modelbest"></a>**Tsinghua University, and ModelBest**: [MiniCPM](models/2024.md#minicpm), [MiniCPM4](models/2025.md#minicpm4), [MiniCPM5-15B-A2.5B](models/2026.md#minicpm5-15b-a25b)
- <a name="apple"></a>**Apple**: [OpenELM](models/2024.md#openelm), [Apple Foundation Model (AFM)](models/2024.md#apple-foundation-model-afm)
- <a name="ibm"></a>**IBM**: [Granite Code](models/2024.md#granite-code), [Granite 4.0](models/2025.md#granite-40), [Granite 4.2](models/2026.md#granite-42)
- <a name="zyphra"></a>**Zyphra**: [Zamba](models/2024.md#zamba), [ZAYA1-8B](models/2026.md#zaya1-8b)
- <a name="bilibili"></a>**Bilibili**: [Index-1.9B](models/2024.md#index-19b)
- <a name="zhipu-ai"></a>**Zhipu AI**: [GLM-4](models/2024.md#glm-4), [GLM-4.1V-Thinking and GLM-4.5V](models/2025.md#glm-41v-thinking-and-glm-45v), [GLM-4.5](models/2025.md#glm-45), [GLM-4.6](models/2025.md#glm-46), [GLM-4.7](models/2025.md#glm-47), [GLM-5](models/2026.md#glm-5), [GLM-5.2](models/2026.md#glm-52), [GLM-5.3](models/2026.md#glm-53)
- <a name="lg-ai-research"></a>**LG AI Research**: [EXAONE 3.0](models/2024.md#exaone-30), [EXAONE 4.0](models/2025.md#exaone-40), [K-EXAONE](models/2026.md#k-exaone), [EXAONE 4.5](models/2026.md#exaone-45), [K-EXAONE 2.0](models/2026.md#k-exaone-20)
- <a name="nous-research"></a>**Nous Research**: [Hermes 3](models/2024.md#hermes-3), [Hermes 4](models/2025.md#hermes-4)
- <a name="tencent"></a>**Tencent**: [Hunyuan-Large](models/2024.md#hunyuan-large), [Hunyuan-TurboS](models/2025.md#hunyuan-turbos), [Hunyuan-A13B](models/2025.md#hunyuan-a13b), [Hy4](models/2026.md#hy4)
- <a name="inf-and-m-a-p"></a>**INF, and M-A-P**: [OpenCoder](models/2024.md#opencoder)
- <a name="answerai-and-lighton"></a>**Answer.AI, and LightOn**: [ModernBERT](models/2024.md#modernbert)
- <a name="minimax"></a>**MiniMax**: [MiniMax-01](models/2025.md#minimax-01), [MiniMax-M1](models/2025.md#minimax-m1), [MiniMax-M2](models/2025.md#minimax-m2), [MiniMax-M3](models/2026.md#minimax-m3), [MiniMax-M3.1-Flash](models/2026.md#minimax-m31-flash)
- <a name="moonshot-ai"></a>**Moonshot AI**: [Kimi k1.5](models/2025.md#kimi-k15), [Moonlight](models/2025.md#moonlight), [Kimi-VL](models/2025.md#kimi-vl), [Kimi-Audio](models/2025.md#kimi-audio), [Kimi-Dev](models/2025.md#kimi-dev), [Kimi K2](models/2025.md#kimi-k2), [Kimi Linear](models/2025.md#kimi-linear), [Kimi K2 Thinking](models/2025.md#kimi-k2-thinking), [Kimi K2.5](models/2026.md#kimi-k25), [Kimi K2.6](models/2026.md#kimi-k26), [Kimi K3](models/2026.md#kimi-k3), [Kimi K3.1 Pro](models/2026.md#kimi-k31-pro)
- <a name="renmin-university-of-china-and-ant-group"></a>**Renmin University of China, and Ant Group**: [LLaDA](models/2025.md#llada), [LLaDA MoE v2](models/2026.md#llada-moe-v2)
- <a name="reka-ai"></a>**Reka AI**: [Reka Flash 3](models/2025.md#reka-flash-3)
- <a name="university-of-hong-kong-and-huawei-noahs-ark-lab"></a>**University of Hong Kong, and Huawei Noah's Ark Lab**: [Dream 7B](models/2025.md#dream-7b)
- <a name="huawei"></a>**Huawei**: [Pangu Ultra](models/2025.md#pangu-ultra)
- <a name="bytedance-seed"></a>**ByteDance Seed**: [Seed1.5-Thinking](models/2025.md#seed15-thinking), [Seed-Coder](models/2025.md#seed-coder), [Seed-OSS](models/2025.md#seed-oss)
- <a name="xiaomi"></a>**Xiaomi**: [MiMo-7B](models/2025.md#mimo-7b), [MiMo-V2-Flash](models/2026.md#mimo-v2-flash), [MiMo-V2.5](models/2026.md#mimo-v25), [MiMo-V2.6](models/2026.md#mimo-v26)
- <a name="prime-intellect"></a>**Prime Intellect**: [INTELLECT-2](models/2025.md#intellect-2), [INTELLECT-3](models/2025.md#intellect-3), [INTELLECT-4](models/2026.md#intellect-4)
- <a name="rednote-hi-lab"></a>**rednote hi lab**: [dots.llm1](models/2025.md#dotsllm1)
- <a name="inception-labs"></a>**Inception Labs**: [Mercury](models/2025.md#mercury)
- <a name="naver-cloud"></a>**NAVER Cloud**: [HyperCLOVA X THINK](models/2025.md#hyperclova-x-think)
- <a name="baidu"></a>**Baidu**: [ERNIE 4.5](models/2025.md#ernie-45), [ERNIE 5.0](models/2026.md#ernie-50), [ERNIE 5.5 Flash](models/2026.md#ernie-55-flash)
- <a name="stepfun"></a>**StepFun**: [Step-3](models/2025.md#step-3), [Step 3.5 Flash](models/2026.md#step-35-flash), [Step 3.7 Flash](models/2026.md#step-37-flash), [Step 5 Preview](models/2026.md#step-5-preview)
- <a name="arcee-ai"></a>**Arcee AI**: [AFM-4.5B](models/2025.md#afm-45b), [Trinity Large](models/2026.md#trinity-large)
- <a name="meituan"></a>**Meituan**: [LongCat-Flash](models/2025.md#longcat-flash), [LongCat-2.5](models/2026.md#longcat-25)
- <a name="preferred-networks"></a>**Preferred Networks**: [PLaMo 2](models/2025.md#plamo-2)
- <a name="mohamed-bin-zayed-university-of-artificial-intelligence"></a>**Mohamed bin Zayed University of Artificial Intelligence**: [K2-Think](models/2025.md#k2-think)
- <a name="swiss-ai-initiative"></a>**Swiss AI Initiative**: [Apertus](models/2025.md#apertus), [Apertus 1.5](models/2026.md#apertus-15)
- <a name="king-abdullah-university-of-science-and-technology"></a>**King Abdullah University of Science and Technology**: [Hala](models/2025.md#hala)
- <a name="servicenow"></a>**ServiceNow**: [Apriel-1.5-15B-Thinker](models/2025.md#apriel-15-15b-thinker), [Apriel Agent Preview](models/2026.md#apriel-agent-preview)
- <a name="ant-group"></a>**Ant Group**: [Ling 2.0](models/2025.md#ling-20), [LLaDA2.0](models/2025.md#llada20), [Ling 2.6 and Ring 2.6](models/2026.md#ling-26-and-ring-26)
- <a name="liquid-ai"></a>**Liquid AI**: [LFM2](models/2025.md#lfm2), [LFM3](models/2026.md#lfm3)
- <a name="boss-zhipin"></a>**Boss Zhipin**: [Nanbeige4-3B](models/2025.md#nanbeige4-3b), [Nanbeige4.3-3B](models/2026.md#nanbeige43-3b)
- <a name="tsinghua-university-peng-cheng-laboratory-and-beijing-houdu-technology"></a>**Tsinghua University, Peng Cheng Laboratory, and Beijing Houdu Technology**: [PCMind-2.1-Kaiyuan-2B](models/2025.md#pcmind-21-kaiyuan-2b)
- <a name="kakao"></a>**Kakao**: [Kanana-2](models/2025.md#kanana-2)
- <a name="iquest-research"></a>**IQuest Research**: [IQuest-Coder-V1](models/2026.md#iquest-coder-v1)
- <a name="norwai"></a>**NorwAI**: [NorwAI LLMs](models/2026.md#norwai-llms)
- <a name="sk-telecom"></a>**SK Telecom**: [A.X K1](models/2026.md#ax-k1), [A.X K2](models/2026.md#ax-k2)
- <a name="eurollm-project"></a>**EuroLLM Project**: [EuroLLM-22B](models/2026.md#eurollm-22b)
- <a name="sarvam-ai"></a>**Sarvam AI**: [Sarvam-105B](models/2026.md#sarvam-105b)
- <a name="maritaca-ai"></a>**Maritaca AI**: [Sabiá-4](models/2026.md#sabiá-4)
- <a name="amalia-project"></a>**AMALIA Project**: [AMALIA](models/2026.md#amalia)
- <a name="kuaishou"></a>**Kuaishou**: [KAT-Coder-V2](models/2026.md#kat-coder-v2)
- <a name="national-institute-of-informatics"></a>**National Institute of Informatics**: [LLM-jp-4](models/2026.md#llm-jp-4)
- <a name="htx-and-mistral-ai"></a>**HTX, and Mistral AI**: [Phoenix-VL 1.5 Medium](models/2026.md#phoenix-vl-15-medium)
- <a name="poolside"></a>**Poolside**: [Laguna M.1 and XS.2](models/2026.md#laguna-m1-and-xs2)
- <a name="jetbrains"></a>**JetBrains**: [Mellum 2](models/2026.md#mellum-2)
- <a name="li-auto"></a>**Li Auto**: [Mach-Mind-4-Flash](models/2026.md#mach-mind-4-flash)
- <a name="thinking-machines-lab"></a>**Thinking Machines Lab**: [Inkling](models/2026.md#inkling), [Inkling 2](models/2026.md#inkling-2)
- <a name="motif-technologies"></a>**Motif Technologies**: [Motif 3](models/2026.md#motif-3)
- <a name="writer"></a>**Writer**: [Palmyra x6](models/2026.md#palmyra-x6)
- <a name="amd"></a>**AMD**: [Instella-MoE](models/2026.md#instella-moe)
- <a name="ai-singapore"></a>**AI Singapore**: [SEA-LION v4.8](models/2026.md#sea-lion-v48)
- <a name="aleph-alpha"></a>**Aleph Alpha**: [Bienenelfe 1](models/2026.md#bienenelfe-1)
- <a name="taobao-and-tmall-group"></a>**Taobao and Tmall Group**: [MNN-Pocket-0.3B](models/2026.md#mnn-pocket-03b)
- <a name="shanghai-innovation-institute"></a>**Shanghai Innovation Institute**: [Nex N3-266B-Base](models/2026.md#nex-n3-266b-base)
- <a name="third-intelligence"></a>**Third Intelligence**: [edama-petit 0.1](models/2026.md#edama-petit-01)
- <a name="perplexity-ai"></a>**Perplexity AI**: [Hydra 1 Flash](models/2026.md#hydra-1-flash)
- <a name="maincode"></a>**Maincode**: [Matilda Quokka 1](models/2026.md#matilda-quokka-1)

<!-- index:end -->

## How to Contribute

This list covers **large language models** themselves; apps, tools, agents and services built on top of LLMs are out of scope.

There are two ways to contribute:

- **Open an issue:** use the [Suggest a new LLM](https://github.com/jd-coderepos/awesome-llms/issues/new?template=new-llm.yml) form, which asks for each property below, and a maintainer will add the entry.
- **Open a pull request:** follow the guidelines below. The pull request description opens with a short checklist to complete.

#### Guidelines

1. The full entries are in the [models](models) folder, with one page per year. Open the page for the year the model was created, such as [models/2026.md](models/2026.md), and click on the small edit button in the top-right corner of the file (see below).

![plot](./img/edit-modal.png)

2. Add the `language model` under an `organization`. If an `organization` does not exist on that page, introduce it as a new `####` heading.

3. Add the `language model` name as a new bullet point, linked to its paper or announcement: `- [Model name](link)`.

4. Beneath it, add values for the following properties for as many as known. `date created` is required, in the form `YYYY-MM-DD`.

  ```yaml
  Title: 
  model family: 
  date created: 
  organization: 
  innovation: 
  pretraining architecture: 
  pretraining task: 
  fine-tuning task: 
  training corpus: 
  optimizer: 
  tokenization: 
  number of parameters: 
  maximum number of parameters (in million): 
  hardware used: 
  hardware information: 
  extension: 
  application: 
  has source code: 
  blog post: 
  license: 
  research problem: 
  ```

5. The tables and the organization list in this README are generated from those pages, so please do not edit them by hand. If you have Python, run `python scripts-and-raw-data/build-index.py` to update them; otherwise a maintainer will do it.

BONUS: You can also add your structured description to the [Open Research Knowledge Graph](https://orkg.org/) by selecting `Add new Paper` from the homepage and using the following [template](https://orkg.org/template/R609825/properties) to describe the model.


## Exporting into a structured format

Aim: to convert the contents of this repo into a [csv file](https://orkg.org/help-center/article/16/Import_CSV_files_in_ORKG) that can be imported into the ORKG via https://orkg.org/csv-import.

Coming soon...


## License

Shield: [![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]

This work is licensed under a
[Creative Commons Attribution-ShareAlike 4.0 International License][cc-by-sa].

[![CC BY-SA 4.0][cc-by-sa-image]][cc-by-sa]

[cc-by-sa]: http://creativecommons.org/licenses/by-sa/4.0/
[cc-by-sa-image]: https://licensebuttons.net/l/by-sa/4.0/88x31.png
[cc-by-sa-shield]: https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg
