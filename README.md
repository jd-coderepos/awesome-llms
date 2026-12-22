<!-- omit in toc -->

# awesome-LLMs [![Awesome](https://awesome.re/badge-flat2.svg)](https://awesome.re)

[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#how-to-contribute)
[![Maintained](https://img.shields.io/badge/maintained-yes-brightgreen.svg)](https://github.com/jd-coderepos/awesome-llms/commits/main)
[![Last commit](https://img.shields.io/github/last-commit/jd-coderepos/awesome-llms)](https://github.com/jd-coderepos/awesome-llms/commits/main)
[![ORKG comparison](https://img.shields.io/badge/ORKG-comparison-blue.svg)](https://orkg.org/comparison/R609337/)
[![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]

A compilation of AWESOME things of Large Language Models (LLMs) is presented. Each LLM is detailed through a structured summary, highlighting shared characteristics for easy comparison. This structured approach aligns with the next-generation scholarly communication standards, allowing seamless integration into any Scholarly Knowledge Graph (SKG). A prime example is the machine-actionable [review article](https://orkg.org/review/R609546) on the Open Research Knowledge Graph ([ORKG](https://orkg.org/)) or the [comprehensive comparison](https://orkg.org/comparison/R609337/) of LLMs.


## Table of Contents

- [awesome-LLMs](#awesome-llms-)
  - [Organizations](#organizations)
	- [OpenAI](#openai)
	- [Google](#google)
	- [Google, and CMU](#google-and-cmu)
	- [Pengcheng Lab, and Baidu](#pengcheng-lab-and-baidu)
	- [Google, and University of Washington](#google-and-university-of-washington)
	- [Salesforce](#salesforce)
	- [Deepmind](#deepmind)
	- [Facebook](#facebook)
	- [Microsoft](#microsoft)
	- [Huggingface](#huggingface)
	- [Google, and Imperial College London](#google-and-imperial-college-london)
	- [Google, and Stanford](#google-and-stanford)
	- [NVidia](#nvidia)
	- [EleutherAI](#eleutherai)
	- [Facebook, Google, and UC Berkeley](#facebook-google-and-uc-berkeley)
	- [UC Berkeley](#uc-berkeley)
	- [AI21](#ai21)
	- [Anthropic](#anthropic)
	- [EleutherAI, Stability.ai, and LMU Munich](#eleutherai-stabilityai-and-lmu-munich)
	- [Amazon](#amazon)
	- [Tsinghua University](#tsinghua-university)
	- [BigScience](#bigscience)
	- [Huggingface, and Big Science](#huggingface-and-big-science)
	- [Meta AI, University of Washington, and University of Hong Kong](#meta-ai-university-of-washington-and-university-of-hong-kong)
	- [Meta AI](#meta-ai)
	- [Stanford University](#stanford-university)
	- [Large Model Systems Organization](#large-model-systems-organization)
	- [Bloomberg, and Johns Hopkins University](#bloomberg-and-johns-hopkins-university)
	- [MosaicML](#mosaicml)
	- [BigCode Project](#bigcode-project)
	- [Technology Innovation Institute](#technology-innovation-institute)
	- [Berkeley AI Research](#berkeley-ai-research)
	- [Cerebras, Mohamed bin Zayed University of Artificial Intelligence, and Inception](#cerebras-mohamed-bin-zayed-university-of-artificial-intelligence-and-inception)
	- [Baichuan Inc.](#baichuan-inc)
	- [Alibaba Cloud](#alibaba-cloud)
	- [Mistral AI](#mistral-ai)
	- [DeepSeek-AI](#deepseek-ai)
	- [EPFL](#epfl)
	- [Carnegie Mellon University, and Princeton University](#carnegie-mellon-university-and-princeton-university)
	- [LLM360](#llm360)
	- [Google DeepMind](#google-deepmind)
	- [Upstage](#upstage)
	- [Singapore University of Technology and Design](#singapore-university-of-technology-and-design)
	- [Allen Institute for AI](#allen-institute-for-ai)
	- [Cohere](#cohere)
	- [Stability AI](#stability-ai)
	- [Equall.ai](#equallai)
	- [01.AI](#01ai)
	- [xAI](#xai)
	- [Shanghai AI Laboratory](#shanghai-ai-laboratory)
	- [RWKV Project](#rwkv-project)
	- [Tsinghua University, and ModelBest](#tsinghua-university-and-modelbest)
	- [Apple](#apple)
	- [IBM](#ibm)
	- [Zyphra](#zyphra)
	- [Zhipu AI](#zhipu-ai)
	- [LG AI Research](#lg-ai-research)
	- [Nous Research](#nous-research)
	- [Tencent](#tencent)
	- [MiniMax](#minimax)
	- [Moonshot AI](#moonshot-ai)
	- [Renmin University of China, and Ant Group](#renmin-university-of-china-and-ant-group)
	- [Reka AI](#reka-ai)
	- [University of Hong Kong, and Huawei Noah's Ark Lab](#university-of-hong-kong-and-huawei-noahs-ark-lab)
	- [Huawei](#huawei)
	- [ByteDance Seed](#bytedance-seed)
	- [Xiaomi](#xiaomi)
	- [Prime Intellect](#prime-intellect)
	- [rednote hi lab](#rednote-hi-lab)
	- [Inception Labs](#inception-labs)
	- [NAVER Cloud](#naver-cloud)
	- [Baidu](#baidu)
	- [StepFun](#stepfun)
	- [Arcee AI](#arcee-ai)
	- [Meituan](#meituan)
	- [Preferred Networks](#preferred-networks)
	- [Mohamed bin Zayed University of Artificial Intelligence](#mohamed-bin-zayed-university-of-artificial-intelligence)
	- [Swiss AI Initiative](#swiss-ai-initiative)
	- [King Abdullah University of Science and Technology](#king-abdullah-university-of-science-and-technology)
	- [ServiceNow](#servicenow)
	- [Ant Group](#ant-group)
	- [Liquid AI](#liquid-ai)
	- [Boss Zhipin](#boss-zhipin)
	- [Tsinghua University, Peng Cheng Laboratory, and Beijing Houdu Technology](#tsinghua-university-peng-cheng-laboratory-and-beijing-houdu-technology)
	- [Kakao](#kakao)
	- [IQuest Research](#iquest-research)
	- [NorwAI](#norwai)
	- [SK Telecom](#sk-telecom)
	- [EuroLLM Project](#eurollm-project)
	- [Sarvam AI](#sarvam-ai)
	- [Maritaca AI](#maritaca-ai)
	- [AMALIA Project](#amalia-project)
	- [Kuaishou](#kuaishou)
	- [National Institute of Informatics](#national-institute-of-informatics)
	- [HTX, and Mistral AI](#htx-and-mistral-ai)
	- [Poolside](#poolside)
	- [JetBrains](#jetbrains)
	- [Li Auto](#li-auto)
	- [Thinking Machines Lab](#thinking-machines-lab)
	- [Motif Technologies](#motif-technologies)
	- [Writer](#writer)
	- [AMD](#amd)
	- [AI Singapore](#ai-singapore)
	- [Shanghai Innovation Institute](#shanghai-innovation-institute)


## Organizations

#### OpenAI

- [GPT-1](https://orkg.org/paper/R370535/R370538)

  ```yaml
  Title: Improving Language Understanding by Generative Pre-Training
  model family: GPT
  date created: 2018-06-01
  organization: OpenAI
  innovation: The paper introduces a framework for natural language understanding by first using generative pre-training on a diverse corpus and then fine-tuning for specific tasks. This approach improved state-of-the-art results on 9 out of 12 datasets, highlighting the potential of unsupervised learning combined with discriminative tasks.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervized discriminative finetuning
  training corpus: BookCorpus, Supervised Finetuning on several task-specific datasets for Natural Language Inference, Question Answering, Sentence similarity, and Classification.
  optimizer: Adam optimizer
  tokenization: byte pair encoding
  number of parameters: 117M
  maximum number of parameters (in million): 117
  application: Text generation, but adaptable to many other NLP tasks when fine tuned.
  has source code: https://github.com/openai/finetune-transformer-lm, https://huggingface.co/docs/transformers/model_doc/openai-gpt
  blog post: https://medium.com/@hyponymous/paper-summary-improving-language-understanding-by-generative-pre-training-7b77babd7086, https://www.reddit.com/r/MachineLearning/comments/n36htr/p_gpt1_annotated_paper_paper_summary/
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GPT-2](https://orkg.org/paper/R370861/R370862)

  ```yaml
  Title: Language models are unsupervised multitask learners
  model family: GPT
  date created: 2019-02-01
  organization: OpenAI
  innovation: It can generate upto 768 words (equivalent to 1 1/2 page), demonstrate that language models begin to learn tasks such as question answering, machine translation, reading comprehension, and summarization without any explicit supervision when trained on a task-agnostic, diverse dataset of millions of web-scraped webpages. The work proposes a central research question: do WebText LMs transfer well across domains and datasets?
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: https://github.com/openai/gpt-2-output-dataset, 8 million web pages (40 GB). 10X GPT . WebText dataset is created by crawling all links at Reddit with at least 3 Karma points.
  tokenization: byte pair encoding
  number of parameters: 124M, 355M, 774M, 1.5B
  maximum number of parameters (in million): 1500
  extension: GPT-2 is a direct scale-up of GPT, with more than 10X the parameters and trained on more than 10X the amount of data., Minor extensions to the GPT architecture (e.g. layer normalization moved to the input of each sub-layer, or increased context size from 512 to 1024)
  application: Text generation, but adaptable to many other NLP tasks when fine tuned.
  has source code: https://huggingface.co/docs/transformers/model_doc/gpt2
  blog post: https://openai.com/research/better-language-models, https://www.philschmid.de/fine-tune-a-non-english-gpt-2-model-with-huggingface
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GPT-3](https://orkg.org/paper/R370897/R370898)

  ```yaml
  Title: Language Models are Few-Shot Learners
  model family: GPT
  date created: 2020-05-01
  organization: OpenAI
  innovation: GPT-3's primary innovation in the context of Large Language Models is its exceptional few-shot learning capabilities, allowing it to make accurate predictions using just a natural language prompt and a few task demonstrations. The model also introduced prompt-based and in-context learning methodologies. However, its vast size (175B parameters) poses challenges for real-world applications., It can generate upto 1,536 words (equivalent to 3 pages)
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: ~ 500B tokens including CommonCrawl (410B), WebText2 (19B), Books1 (12B), Books2 (55B), and Wikipedia (3B)
  number of parameters: 125M, 350M, 774M, 1.3B, 2.7B, 6.7B, 13B, 175B
  maximum number of parameters (in million): 175000
  hardware used: Nvidia V100 GPU
  hardware information: All models were trained on V100 GPU’s on part of a high-bandwidth cluster provided by Microsoft.
  extension: Same as GPT-2 with the only addition of alternating dense and locally banded sparse attention patterns, inspired by the Sparse Transformer
  application: Initially text generation, but has over time been used for a large range of applications in areas such as code generation, but also image and audio generation
  has source code: https://platform.openai.com/docs/models/gpt-3-5, https://github.com/openai/gpt-3
  blog post: https://medium.com/analytics-vidhya/openai-gpt-3-language-models-are-few-shot-learners-82531b3d3122, https://openai.com/blog/gpt-3-apps
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DALL-E](https://orkg.org/paper/R370903/R370904)

  ```yaml
  Title: Zero-Shot Text-to-Image Generation
  model family: GPT
  date created: 2021-01-01
  organization: OpenAI
  innovation: The paper introduces a model with remarkable generalization, capable of creatively interpreting and combining unusual textual concepts into images. It also demonstrates combinatorial generalization and zero-shot image-to-image translation controlled by natural language, showcasing advancements in LLMs for text-to-image synthesis.
  pretraining architecture: Decoder
  pretraining task: Caption prediction
  training corpus: 250 million text-images pairs from the internet
  optimizer: Adam optimizer
  tokenization: BPE-ecnode
  number of parameters: 12B
  maximum number of parameters (in million): 12000
  hardware used: NVIDIA V100 (16GB) GPU
  extension: A differential variational auto-encoder is used to learn the visual codebook. The transformer is a variation of GPT-3
  application: Text to image
  has source code: https://github.com/openai/DALL-E, https://github.com/borisdayma/dalle-mini
  blog post: https://openai.com/blog/dall-e/, https://ml.berkeley.edu/blog/posts/dalle2/
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

- [CLIP](https://orkg.org/paper/R370907/R370908)

  ```yaml
  Title: Learning Transferable Visual Models From Natural Language Supervision
  model family: Also using Resnet, ViT, and vanilla transformer for text, CLIP
  date created: 2021-02-01
  organization: OpenAI
  innovation: CLIP, in the context of Large Language Models, introduces a novel approach by leveraging natural language supervision with a dataset of 400 million (image, text) pairs. It excels in zero-shot learning, allowing it to classify images using textual descriptions without prior training on specific categories. This integration of vision and language offers a flexible, scalable solution with potential for diverse applications.
  pretraining architecture: Encoder
  pretraining task: predict which of the N × N possible (image, text) pairings across a batch actually occurred
  training corpus: WIT (WebImageText) - 400 million text,image pairs
  optimizer: Adam optimizer
  hardware used: Nvidia V100 GPU
  hardware information: The largest ResNet model, RN50x64, took 18 days to train on 592 V100 GPUs while the largest Vision Transformer took 12 days on 256 V100 GPUs.
  extension: Combines Resnet and ViT for the visual encoding with Transformer for the Textual encoder
  application: Image/Object classification
  has source code: https://github.com/openai/CLIP, https://huggingface.co/docs/transformers/model_doc/clip
  blog post: https://openai.com/research/clip, https://medium.com/axinc-ai/clip-learning-transferable-visual-models-from-natural-language-supervision-4508b3f0ea46
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLIDE](https://orkg.org/paper/R370931/R370932)

  ```yaml
  Title: GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models
  model family: Diffusion models
  date created: 2021-12-01
  organization: OpenAI
  innovation: The paper introduces two guidance techniques for text-guided image synthesis: CLIP guidance and classifier-free guidance. Of the two, classifier-free guidance produces higher-quality, photorealistic images that align closely with textual descriptions, outperforming previous models like DALL-E in evaluations.
  pretraining architecture: Encoder
  pretraining task: Caption prediction
  training corpus: Same as DALL-E
  number of parameters: 3.5B diffusion model (2.3B for visual encoding, 1.2B for textual) + 1.5B for model for upsampling
  maximum number of parameters (in million): 3500
  extension: GLIDE can be seen as an extension of the ADM (Ablated Diffusion Model) by the same authors. However, ADM is not per se a transformer architecture although it does resemble one in some of the configurations the authors use. Given that ADM is by the same authors and was quickly followed up by GLIDE, I think it is fair to consider GLIDE as the first of its kind.
  application: Text to image
  has source code: https://github.com/openai/glide-text2im
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [InstructGPT](https://orkg.org/paper/R370985/R370986)

  ```yaml
  Title: Training language models to follow instructions with human feedback
  model family: GPT
  date created: 2022-01-01
  organization: OpenAI
  innovation: Better alignment of LLMs with human expectations using reinforcement learning through human feedback
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement Learning from Human Feedback
  training corpus: Same as GPT3 for pretraining, but finetuned and optimized using labeler data and prompts
  number of parameters: Same as GPT3
  extension: GPTInstruct starts off with a pretrained GPT3 model and adds reward modeling through reinforcement learning after a supervised finetuning
  application: Knowledge-intensive dialog or language tasks
  has source code: https://github.com/openai/following-instructions-human-feedback
  blog post: https://sh-tsang.medium.com/review-instructgpt-training-language-models-to-follow-instructions-with-human-feedback-7fce4bf9059a, https://openai.com/research/instruction-following
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DALL-E 2](https://orkg.org/paper/R370957/R370958)

  ```yaml
  Title: Hierarchical Text-Conditional Image Generation with CLIP Latents
  model family: GLIDE, CLIP
  date created: 2022-04-01
  organization: OpenAI
  pretraining architecture: Encoder/Decoder
  pretraining task: Caption prediction
  training corpus: Combination of the DALL-E and CLIP datasets
  number of parameters: 3.5B
  maximum number of parameters (in million): 3500
  extension: Combines CLIP encoder and Diffusion decoder similar to GLIDE
  application: Text to image
  blog post: https://openai.com/product/dall-e-2, https://labs.openai.com/
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [ChatGPT](https://orkg.org/paper/R606142)

  ```yaml
  Title: Introducing ChatGPT
  model family: GPT
  date created: 2022-11-30
  organization: OpenAI
  innovation: trained using Reinforcement Learning from Human Feedback (RLHF) to obtain better model alignment, It can generate upto 3000 words (equivalent to 6 pages), Supports input context length of 2048 tokens
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Step 3. RLHF using Proximal Policy Optimization, Step 2. Collect comparison data and train a reward model, Step 1. Supervized fine-tuning
  training corpus: Human written prompt and interaction dataset collected through the OpenAI API
  number of parameters: 175B
  maximum number of parameters (in million): 175000
  hardware information: trained on an Azure AI supercomputing infrastructure
  application: provide human-like conversational interactions and assist users in answering questions, generating text, providing recommendations, and engaging in natural language conversations.
  blog post: https://openai.com/blog/chatgpt
  license: Closed source, accessible through API
  research problem: transformer model, Large Language Models (LLMs)
  ```

- [GPT-4](https://orkg.org/paper/R603883)

  ```yaml
  Title: GPT-4 Technical Report
  model family: GPT
  date created: 2023-03-14
  organization: OpenAI
  innovation: It can generate upto 24000 words (equivalent to 48 pages), Supports input context length between 8192 and 32,768 tokens depending on the model version
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement Learning from Human Feedback, Rule-Based Reward Model
  number of parameters: 170T
  maximum number of parameters (in million): 170000000
  extension: a large-scale, multimodal model which can accept image and text inputs and produce text outputs
  application: Creating highly realistic and contextually accurate human-like text generation
  blog post: https://openai.com/research/gpt-4
  license: Closed source, accessible through API
  research problem: transformer model, Large Language Models (LLMs)
  ```

- [GPT-4o](https://arxiv.org/abs/2410.21276)

  ```yaml
  Title: GPT-4o System Card
  model family: GPT
  date created: 2024-05-13
  organization: OpenAI
  innovation: Autoregressive omni model trained end-to-end across text, vision and audio, so the same neural network processes all inputs and outputs; it can respond to audio in as little as 232 milliseconds, similar to human conversational response time.
  training corpus: Text, image, audio and video data up to October 2023, including selected public web data, code and mathematics, and proprietary data from partnerships
  extension: GPT-4o mini
  application: Multimodal chat, real-time voice conversation, vision tasks
  blog post: https://openai.com/index/hello-gpt-4o/
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [o1](https://arxiv.org/abs/2412.16720)

  ```yaml
  Title: OpenAI o1 System Card
  model family: GPT
  date created: 2024-12-21
  organization: OpenAI
  innovation: Models trained with large-scale reinforcement learning to reason with a chain of thought before answering; they can reason about safety policies in context (deliberative alignment), improving robustness to jailbreaks.
  fine-tuning task: Large-scale reinforcement learning on chains of thought, deliberative alignment
  extension: o1-mini
  application: Mathematics, coding, science and complex reasoning
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GPT-5](https://arxiv.org/abs/2601.03267)

  ```yaml
  Title: OpenAI GPT-5 System Card
  model family: GPT
  date created: 2025-08-07
  organization: OpenAI
  innovation: A unified system with a fast model for most questions, a deeper reasoning model for harder problems, and a real-time router that picks between them from the conversation type, complexity, tool needs and explicit user intent.
  extension: gpt-5-main, gpt-5-thinking, mini versions
  application: Chat, reasoning, coding, agents
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [gpt-oss](https://arxiv.org/abs/2508.10925)

  ```yaml
  Title: gpt-oss-120b & gpt-oss-20b Model Card
  model family: GPT
  date created: 2025-08-08
  organization: OpenAI
  innovation: Open-weight Mixture-of-Experts reasoning models with adjustable reasoning effort, trained for agentic use (web browsing, a Python tool and developer-defined functions) and released under Apache 2.0.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  training corpus: Trillions of tokens of text focused on STEM, coding and general knowledge, filtered for hazardous biosecurity content; knowledge cutoff June 2024
  tokenization: o200k_harmony BPE tokenizer (open-sourced in TikToken)
  number of parameters: gpt-oss-120b: 116.8B total, 5.1B active; gpt-oss-20b: 20.9B total, 3.6B active
  maximum number of parameters (in million): 116800
  hardware used: NVIDIA H100 GPUs
  hardware information: Training gpt-oss-120b took 2.1 million H100-hours; gpt-oss-20b needed almost 10x fewer.
  extension: gpt-oss-20b
  application: Reasoning, agentic tool use, local deployment
  has source code: https://github.com/openai/gpt-oss, https://huggingface.co/openai/gpt-oss-120b
  blog post: https://openai.com/index/introducing-gpt-oss/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Google

- [BERT](https://orkg.org/paper/R370558)

  ```yaml
  Title: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
  model family: BERT
  date created: 2018-10-01
  organization: Google
  innovation: BERT's primary innovation in Language Model Learning is the "masked language model" (MLM) approach, inspired by the Cloze task. This method masks random tokens in a sentence and trains the model to predict them, enabling bidirectional context understanding.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling
  fine-tuning task: Next Sentence Prediction
  training corpus: Toronto Book Corpus and Wikipedia (3.3B Tokens)
  optimizer: Adam optimizer
  tokenization: WordPiece
  number of parameters: Base = 110M, Large = 340M
  maximum number of parameters (in million): 340
  application: General Language Understanding and Question Answering. Many other language applications followed
  has source code: https://huggingface.co/docs/transformers/model_doc/bert
  blog post: https://colab.research.google.com/github/NielsRogge/Transformers-Tutorials/blob/master/BERT/Fine_tuning_BERT_(and_friends)_for_multi_label_text_classification.ipynb, https://www.philschmid.de/bert-text-classification-in-a-different-language
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [ALBERT](https://orkg.org/paper/R370867/R370868)

  ```yaml
  Title: ALBERT: A Lite BERT for Self-supervised Learning of Language Representations
  model family: BERT
  date created: 2019-09-01
  organization: Google
  innovation: The main innovation of the work is ALBERT, a language model that improves on existing large models like BERT by employing parameter reduction techniques, such as factorized embeddings and cross-layer parameter sharing. This allows ALBERT to achieve better performance and efficiency on natural language understanding tasks by training larger models with fewer parameters.
  pretraining architecture: Encoder
  pretraining task: Next Sentence Prediction, Masked Language Modeling
  training corpus: Same as BERT
  optimizer: LAMB optimizer
  tokenization: sentencepiece
  number of parameters: Base = 12M, Large = 18M, XLarge = 60M
  maximum number of parameters (in million): 60
  hardware used: Cloud TPUv3
  extension: Compressed version of BERT using parameter sharing, which is much more efficient given the same number of parameters
  application: Same as BERT
  has source code: https://github.com/google-research/albert, https://huggingface.co/docs/transformers/model_doc/albert
  blog post: https://ai.googleblog.com/2019/12/albert-lite-bert-for-self-supervised.html
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [T5](https://orkg.org/paper/R370878)

  ```yaml
  Title: Exploring the limits of transfer learning with a unified text-to-text transformer
  model family: T5
  date created: 2019-10-01
  organization: Google
  innovation: The main innovation of Google's T5 language model is its "text-to-text" framework, where various tasks are formulated as converting input text to output text. This unified approach allows T5 to achieve state-of-the-art performance on diverse tasks without task-specific modifications, simplifying training and deployment. This innovation enhances efficiency and effectiveness in real-world applications of large language models.
  pretraining architecture: Encoder/Decoder
  pretraining task: Span Corruption
  fine-tuning task: finetuning on downstream tasks one at a time
  training corpus: Colossal Clean Crawled Corpus
  optimizer: AdaFactor
  tokenization: sentencepiece
  number of parameters: 60M, 220M, 770M, 3B, and 11B
  maximum number of parameters (in million): 11000
  hardware used: TPUv3
  hardware information: we use a combination of model and data parallelism and train models on “slices” of Cloud TPU Pods. TPU pods are are multi-rack ML  supercomputers that contain 1,024 TPU v3 chips connected via a high-speed 2D mesh interconnect with supporting CPU host machines.
  extension: Same as original Transformer with some additions such as relative positional embeddings like Transformer XL
  application: Diverse set of downstream tasks including machine translation, question answering, abstractive summarization, and text classification
  has source code: https://github.com/google-research/text-to-text-transfer-transformer, https://huggingface.co/docs/transformers/model_doc/t5
  blog post: https://ai.googleblog.com/2020/02/exploring-transfer-learning-with-t5.html
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Big Bird](https://orkg.org/paper/R370899/R370900)

  ```yaml
  Title: Big Bird: Transformers for Longer Sequences
  model family: BERT
  date created: 2020-07-01
  organization: Google
  innovation: BigBird introduces a sparse attention mechanism, allowing it to efficiently handle sequences up to 8 times longer than traditional models like BERT. It combines global, sliding window, and random attention patterns to capture both local and long-range dependencies. This innovation enables superior performance on various NLP tasks without sacrificing efficiency.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling
  training corpus: Books, CC-News, Stories and Wikipedia
  tokenization: byte pair encoding
  number of parameters: Depends on the overall architecture
  extension: Big Bird can extend other architectures such as BERT, Pegasus, or RoBERTa by using a sparse attention mechanism that elminates the quadratic dependency thus making it more suitable for longer sequences
  application: Particularly well suited for longer sequences, not only in text but also e.g. in genomics
  has source code: https://github.com/google-research/bigbird, https://huggingface.co/docs/transformers/model_doc/big_bird
  blog post: https://ai.googleblog.com/2021/03/constructing-transformers-for-longer.html, https://huggingface.co/blog/big-bird
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [ViT](https://orkg.org/paper/R370901/R370902)

  ```yaml
  Title: An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
  model family: BERT
  date created: 2020-10-01
  organization: Google
  innovation: The Vision Transformer (ViT) applies Transformers, typically used in NLP, directly to image patches without image-specific biases. It excels when pre-trained on larger datasets, outperforming traditional convolutional models like ResNets. This approach challenges the dominance of convolutional architectures in computer vision, mirroring the Transformer's rise in NLP.
  pretraining architecture: Encoder
  pretraining task: image classification
  training corpus: From standard Imagenet to JFT-300M (large inhouse dataset)
  optimizer: Adam optimizer
  number of parameters: 86M(Base) to 632M (Huge)
  maximum number of parameters (in million): 632
  hardware used: Cloud TPUv3
  hardware information: the ViT-L/16 model pre-trained on the public ImageNet-21k dataset could be trained using a standard cloud TPUv3 with 8 cores in approximately 30 days.
  extension: Extension of BERT architecture to train on patches of images
  application: image classification
  has source code: https://github.com/google-research/vision_transformer, https://huggingface.co/docs/transformers/model_doc/vit
  blog post: https://www.v7labs.com/blog/vision-transformer-guide
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Switch](https://orkg.org/paper/R216396/R370905)

  ```yaml
  Title: Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
  model family: T5
  date created: 2021-01-01
  organization: Google
  innovation: The Switch Transformer introduces a sparsely-activated model approach, enhancing the Mixture of Experts (MoE) models by simplifying their routing algorithm and reducing computational costs. It enables training large models with lower precision formats like bfloat16 and achieves up to 7x faster pre-training speeds. This innovation pushes LLM boundaries, scaling up to trillion parameter models with significant efficiency gains.
  pretraining architecture: Encoder/Decoder
  pretraining task: denoising autoencoder
  training corpus: Colossal Clean Crawled Corpus
  number of parameters: 1T
  maximum number of parameters (in million): 1000000
  hardware used: TPUv3
  hardware information: All models are trained with the same amount of computation (32 cores) and on the same hardware (TPUv3).
  extension: Goal to increase parameter count while keeping FLOP operations constant by using efficient routing of MoE (Mixture of Experts)
  application: General language tasks (e.g. question answering)
  has source code: https://github.com/google-research/t5x, https://github.com/tensorflow/mesh/blob/master/mesh_tensorflow/transformer/moe.py
  blog post: https://www.alexanderthamm.com/en/blog/switch-transformer-upscaling-to-over-a-billion-parameters/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLaM](https://orkg.org/paper/R370929/R370930)

  ```yaml
  Title: GLaM: Efficient Scaling of Language Models with Mixture-of-Experts
  model family: Transformer
  date created: 2021-12-01
  organization: Google
  innovation: GLaM introduces a sparsely activated mixture-of-experts architecture, allowing it to scale to 1.2 trillion parameters while consuming only 1/3 of GPT-3's training energy. Despite its size, it achieves superior performance on 29 NLP tasks and is more energy-efficient than dense models like GPT-3.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 1.6T tokens including web pages filtered by Wikipedia and books for quality
  optimizer: AdaFactor
  tokenization: sentencepiece
  number of parameters: 1.2T across 64 experts, but only 96B get activated for inference
  maximum number of parameters (in million): 1200000
  hardware used: cloud TPU-v4
  hardware information: the GLaM (64B/64E) training after 600B tokens consumes 456 MWh, about 1/3 of the energy cost of 1287 MWh used by GPT-3. Moreover, to reach similar (and slightly exceeded) scores as GPT-3, we train using 1,024 TPU-v4 chips for 574 hours (with 280B tokens). This consumes 213 MWh or 1/6 of the GPT-3 energy cost.
  extension: GLaM introduces a Mixture of 64 Experts to increase parameter count and generalization properties in a somewhat standard decoder-only. Transformer architecture. Only two experts get activated at a time per token, which makes the model also more efficient in training and inference.
  application: General language modeling - tested across 29 NLP tasks
  blog post: https://ai.googleblog.com/2021/12/more-efficient-in-context-learning-with.html
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [LAMDA](https://orkg.org/paper/R370942)

  ```yaml
  Title: LaMDA: Language Models for Dialog Applications
  model family: LaMDA-PT
  date created: 2022-01-01
  organization: Google
  innovation: LaMDA is a specialized dialog model that emphasizes safety and factual grounding. The model's innovation lies in its fine-tuning with annotated data and its ability to consult external knowledge sources. This approach aims to produce more accurate and safer dialog responses compared to traditional LLMs.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: based on multi-turn crowdsourced dialog datasets, LaMDA-PT is finetuned in a mix of generative tasks that generate response given contexts, and discriminative tasks that evaluate quality and safety of a response in context 
  training corpus: 1.56T words from public dialog data and other public web documents. Overall, it consists of 2.97B documents, 1.12B dialogs, and 13.39B dialog utterances, for a total of 1.56T words
  tokenization: sentencepiece
  number of parameters: 137B
  maximum number of parameters (in million): 137000
  hardware used: TPUv3
  hardware information: LaMDA was pretrained on 1024 TPU-v3 chips for a total of about 57.7 days, and 256K tokens per batch
  extension: LAMDA focuses on how to improve safety, quality, and groundeness using different fine-tuning strategies
  application: General language modeling, such as translation, summarization, question and answers
  has source code: https://github.com/conceptofmind/LaMDA-rlhf-pytorch
  blog post: https://ai.googleblog.com/2022/01/lamda-towards-safe-grounded-and-high.html, https://blog.google/technology/ai/lamda/
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [FLAN](https://orkg.org/paper/R376011)

  ```yaml
  Title: Finetuned language models are zero-shot learners
  model family: LaMDA-PT
  date created: 2022-02-08
  organization: Google
  innovation: The primary innovation of FLAN in the context of Large Language Models is instruction tuning, where models are finetuned on datasets described via natural language instructions. This method significantly enhances zero-shot learning abilities, with FLAN outperforming the 175B GPT-3 on numerous tasks. The approach emphasizes human-like prompts over traditional model-specific prompts used in models like GPT-3 and T5.
  pretraining architecture: Decoder
  fine-tuning task: Instruction Tuning
  training corpus: FLAN is instruction tuned on 25 tasks spanning 62 datasets., LaMDA-PT is is pretrained on a collection of web documents (including those with computer code), dialog data, and Wikipedia, tokenized into 2.49T BPE tokens with a 32k vocabulary
  optimizer: AdaFactor
  tokenization: sentencepiece
  number of parameters: 137B
  maximum number of parameters (in million): 137000
  hardware used: TPUv3
  hardware information: instruction tuning takes around 60 hours on a TPUv3 with 128 cores
  extension: Zero-shot task learning. The output space for a given task is either one of several classes (classification) or free text (generation).
  application: language understanding and generation tasks such as inference, sentiment analysis, paraphrase, closed-book QA, reading comprehension, coreference, summarization, translation, commonsense reasoning, and struct-to-text
  has source code: https://github.com/google-research/FLAN
  blog post: http://rylanschaeffer.github.io/blog_posts/2022-01-20-google-brain-flan.html, https://ai.googleblog.com/2021/10/introducing-flan-more-generalizable.html
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [PaLM](https://orkg.org/paper/R370963/R370964)

  ```yaml
  Title: PaLM: Scaling Language Modeling with Pathways
  model family: PaLM
  date created: 2022-04-01
  organization: Google
  innovation: To demonstrate the first large-scale use of Pathways -- a new ML system which enables training a single model across thousands or tens of thousands of accelerator chips in a highly efficient manner. With Pathways, they trained a 540B parameter language model on 6144 TPU v4 chips at efficiency levels that could not be reached before for models of this scale. E.g., GPT-3 (175B), Gopher (280B), Megatron-Turing-NLG (530B).
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 780B tokens from multilingual social media conversations (50%), multilingual filtered webpages (27%), books in English (13%), code from Github (5%), multilingual Wikipedia (4%), and news in English (1%). Code includes 24 programming languages.
  optimizer: AdaFactor
  tokenization: sentencepiece
  number of parameters: 8B, 62B, and 540B
  maximum number of parameters (in million): 540000
  hardware used: TPUv4
  hardware information: PaLM 540B is trained over two TPU v4 Pods connected over data center network (DCN) using a combination of model and data parallelism. Each Pod has 3072 TPU v4 chips attached to 768 hosts.
  extension: PaLM uses a typical decoder-only transformer architecture, but adds quite a few extensions: SwiGLU activations, parallel layers, multi-query attention, RoPE embeddings, Shared Input-Output Embeddings, no biases, and a 256k SentencePiece vocabulary generated from the training data
  application: PaLM is designed as a general purpose language model with applicability to hundreds of different language tasks
  has source code: https://github.com/lucidrains/PaLM-pytorch
  blog post: https://blog.google/technology/ai/introducing-pathways-next-generation-ai-architecture/, https://ai.googleblog.com/2022/04/pathways-language-model-palm-scaling-to.html
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [UL2](https://orkg.org/paper/R595146)

  ```yaml
  Title: Ul2: Unifying language learning paradigms
  model family: Transformer
  date created: 2022-05-01
  organization: Google
  innovation: The paper introduces the UL2 model, a unified framework for pre-training in NLP, featuring a novel Mixture-of-Denoisers (MoD) objective. This objective smoothly integrates various pre-training paradigms, such as span corruption and prefix language modeling. Additionally, UL2 introduces dynamic "mode switching" between different denoisers and showcases superior performance across diverse NLP tasks.
  pretraining architecture: Encoder/Decoder
  pretraining task: Mixture-of-Denoisers, which combines diverse pretraining paradigms together
  training corpus: 1 trillion tokens on C4
  optimizer: AdaFactor
  tokenization: sentencepiece
  number of parameters: 20B
  maximum number of parameters (in million): 20000
  hardware used: TPUv4
  hardware information: We use a batch size of 1024 and 512 TPUv4 chips for pretraining this model. UL20B is trained with Jax and T5X infrastructure. We release and open source T5X-based model checkpoints of this 20B model
  extension: UL2-20B (Unifying Language Learning) can be interpreted as a model that is quite similar to T5 but trained with a different objective and slightly different scaling knobs.
  application: A unified framework for pre-training models that are universally effective across datasets and setups.
  has source code: https://github.com/google-research/google-research/tree/master/ul2
  blog post: https://blog.research.google/2022/10/ul2-20b-open-source-unified-language.html
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Imagen](https://orkg.org/paper/R370975/R370976)

  ```yaml
  Title: Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding
  model family: Diffusion models, CLIP, T5
  date created: 2022-06-01
  organization: Google
  innovation: The "Imagen" model innovatively merges transformer language models with high-fidelity diffusion techniques to produce photorealistic images from text descriptions. This demonstrates that embeddings from text-only pretrained large language models are highly effective for text-to-image synthesis.
  pretraining architecture: T5 (or CLIP or BERT) for frozen text encoder + U-net architecture for cascaded diffusion models for text to image
  pretraining task: image/text pair prediction
  training corpus: a combination of internal datasets, with ? 460M image-text pairs, and the publicly available Laion dataset, with ? 400M image-text pairs
  optimizer: AdaFactor
  number of parameters: 2B
  maximum number of parameters (in million): 2000
  hardware used: TPUv4
  hardware information: use 256 TPU-v4 chips for our base 64 x 64 model, and 128 TPU-v4 chips for both super-resolution models
  extension: Imagen adds a few extensions to the U-net diffusion architecture (pooled embedding vector, cross attention over text embeddings, and Layer Normalizations)
  application: Text to image
  blog post: https://imagen.research.google/
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Minerva](https://orkg.org/paper/R370978)

  ```yaml
  Title: Solving Quantitative Reasoning Problems with Language Models
  model family: PaLM
  date created: 2022-06-01
  organization: Google
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Same as PaLM + 118GB dataset of scientific papers from the arXiv preprint server and web pages that contain mathematical expressions using LaTeX, MathJax, or other mathematical typesetting formats
  number of parameters: 540B
  maximum number of parameters (in million): 540000
  extension: Extends PaLM by fine-tuning on the mathematical dataset
  application: Mathematical reasoning
  blog post: https://ai.googleblog.com/2022/06/minerva-solving-quantitative-reasoning.html
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Flan-T5](https://orkg.org/paper/R375926/R375931)

  ```yaml
  Title: Scaling instruction-finetuned language models
  model family: T5
  date created: 2022-11-01
  organization: Google
  innovation: this paper explores instruction finetuning with a particular focus on (1) scaling the number of tasks (1.8K fine-tuning tasks), (2) scaling the model size, and (3) finetuning on chain-of-thought data. This approach is compatible with various model sizes and architectures, with Flan-T5 models notably outperforming baseline T5 models.
  pretraining architecture: Encoder/Decoder
  pretraining task: Span Corruption
  fine-tuning task: Instruction Tuning
  training corpus: Flan finetuned with tasks in Muffin, T0-SF, NIV2, and CoT
  optimizer: AdaFactor
  number of parameters: 80M (Flan-T5-Small), 250M (Flan-T5-Base), 780M (FLan-T5-Large), 3B (Flan-T5-XL), and 11B (Flan-T5-XXL).
  maximum number of parameters (in million): 11000
  hardware used: TPUv3
  extension: instruction finetuning with a particular focus on (1) scaling the number of tasks, (2) scaling the model size, and (3) finetuning on chain-of-thought data
  application: The primary use is to underestand how to improve large language models with the right kind of instruction fine-tuning. The focus is research on zero-shot and in-context few-shot learning NLP tasks, such as reasoning, and question answering; advancing fairness and safety research, and understanding limitations of current large language models
  has source code: https://github.com/google-research/t5x, https://huggingface.co/docs/transformers/model_doc/flan-t5
  blog post: https://ai.googleblog.com/2023/02/the-flan-collection-advancing-open.html
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Flan-PaLM](https://orkg.org/paper/R375926/R595030)

  ```yaml
  Title: Scaling instruction-finetuned language models
  model family: PaLM
  date created: 2022-11-01
  organization: Google
  innovation: The paper introduced an extended instruction fine-tuning for the Flan-PaLM model, scaling it to a 540B-parameter size and 1.8K fine-tuning tasks. They incorporated chain-of-thought (CoT) data, which enhanced performance across evaluations. This approach is compatible with various model sizes and architectures
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction Tuning
  training corpus: Flan finetuned with tasks in Muffin, T0-SF, NIV2, and CoT
  optimizer: AdaFactor
  number of parameters: 8B, 62B, 540B
  maximum number of parameters (in million): 540000
  hardware used: TPUv4
  hardware information: use 0.2% of the pre-training compute to instruction-finetune Flan-PaLM 540B (approximately 512 v4 TPU chips for 37 hours)
  extension: Flan-PaLM is generated by "Flan Finetuning" the PaLM models: (1) scaling the number of tasks to 1,836, (2) scaling the model size, and (3) finetuning on chain-of-thought data.
  application: Same as Flan-T5. The goal is to show Flan finetuning can even improve on the largest Google LMs (+9.4% improvement average across tasks), with improvements to chain of thought, self consistency, multilingual tasks, arithmetic reasoning
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MedGemma](https://arxiv.org/abs/2507.05201)

  ```yaml
  Title: MedGemma Technical Report
  model family: Gemma
  date created: 2025-07-07
  organization: Google
  innovation: Tunes Gemma 3 for medical images and text while keeping its general skills, giving developers an open starting point for health applications that need little extra data.
  pretraining architecture: Decoder with medically tuned SigLIP vision encoder
  pretraining task: Causal language modeling over text and images (training from Gemma 3)
  fine-tuning task: Distillation from a larger instruction-tuned teacher, Reinforcement learning
  training corpus: De-identified medical images, reports and medical question answering data
  tokenization: SentencePiece, vocabulary of 262,000
  number of parameters: 4B, 27B
  maximum number of parameters (in million): 27000
  hardware used: TPUv4, TPUv5e and TPUv5p
  extension: MedSigLIP, MedGemma 1.5
  application: Medical image interpretation, medical question answering, report generation
  has source code: https://github.com/google-health/medgemma, https://huggingface.co/google/medgemma-27b-text-it
  license: Health AI Developer Foundations Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MedGemma 2](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card)

  ```yaml
  Title: MedGemma 2 (model card and blog post)
  model family: Gemma
  date created: 2026-12-03
  organization: Google
  innovation: Rebuilds MedGemma on Gemma 4, adding tool calling and grounding for clinical agents, with one version for servers and one small enough for a phone.
  pretraining architecture: Decoder with vision encoder; Mixture-of-Experts in the 26B version
  pretraining task: Causal language modeling over text and images, plus audio in E4B (post-training of Gemma 4)
  fine-tuning task: Post-training on medical data
  training corpus: De-identified and licensed medical text, health records, radiology, pathology, eye and skin images
  number of parameters: E4B, 26B (4B activated)
  maximum number of parameters (in million): 26000
  extension: MedGemma 2 E4B, MedGemma 2 26B-A4B
  application: Clinical agents, medical image interpretation, health record analysis
  has source code: https://huggingface.co/google/medgemma-2-26B-A4B-it
  blog post: https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/
  license: Health AI Developer Foundations Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Google, and CMU

- [Transformer XL](https://orkg.org/paper/R370542/R370546)

  ```yaml
  Title: Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context
  date created: 2019-01-01
  organization: Google, CMU
  innovation: Transformer-XL introduces a segment-level recurrence mechanism and a novel positional encoding scheme to overcome the fixed-length context limitations of traditional Transformers. This allows it to capture dependencies 80% longer than RNNs and 450% longer than vanilla Transformers, addressing context fragmentation and improving efficiency in language modeling.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Different training datasets depending on experiments, but baseline is Wikitext-103
  tokenization: byte pair encoding
  number of parameters: 151M
  maximum number of parameters (in million): 151
  hardware information: state-of-the-art results reported in the paper were obtained by training the model on a large-scale TPU cluster
  extension: Relative positioned embeddings enable longer-context attention when compared to vanilla Transformer model
  application: General language tasks
  has source code: https://github.com/chiayewken/transformer_xl, https://huggingface.co/docs/transformers/model_doc/transfo-xl
  blog post: https://ai.googleblog.com/2019/01/transformer-xl-unleashing-potential-of.html
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

- [XLNet](https://orkg.org/paper/R130126/R370865)

  ```yaml
  Title: XLNet: Generalized Autoregressive Pretraining for Language Understanding
  model family: Transformer XL
  date created: 2019-05-01
  organization: Google, CMU
  innovation: XLNet introduces a generalized autoregressive pretraining method that captures bidirectional context by considering all possible permutations of the factorization order. This approach overcomes BERT's limitations related to data corruption and token independence. Additionally, XLNet integrates techniques from Transformer-XL and offers architectural improvements for permutation-based modeling.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Same as BERT + Giga5 (16GB text), and and aggressively filtered ClueWeb 2012-B (19GB), Common Crawl (110 GB)
  optimizer: Adam weight decay optimizer
  number of parameters: Base=117M, Large=360M
  maximum number of parameters (in million): 360
  hardware used: TPUv3
  hardware information: train on 512 TPU v3 chips for 500K steps with an Adam weight decay optimizer, linear learning rate decay, and a batch size of 8192, which takes about 5.5 days
  extension: This model basically adapts Transformer XL architecture to permutation-based LM
  application: General language tasks
  has source code: https://huggingface.co/docs/transformers/model_doc/xlnet
  blog post: https://towardsdatascience.com/xlnet-explained-in-simple-terms-255b9fb2c97c
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Pengcheng Lab, and Baidu

- [ERNIE](https://orkg.org/paper/R575541/R595026)

  ```yaml
  Title: ERNIE: Enhanced Language Representation with Informative Entities
  model family: BERT
  date created: 2019-05-01
  organization: Pengcheng Lab, Baidu
  innovation: ERNIE innovatively incorporates knowledge from knowledge graphs (KGs) into language representation models. It fuses lexical, syntactic, and knowledge information, enabling enhanced performance on knowledge-driven tasks. This approach sets ERNIE apart from traditional models like BERT, which primarily rely on textual context.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling
  training corpus: English Wikipedia + Wikidata for entitites (note that they initialize model to original BERT parameter values
  optimizer: Adam optimizer
  number of parameters: Ernie-ViLG 2.0 = 10B, Ernie 3.0 Titan = 260B
  maximum number of parameters (in million): 260000
  extension: Uses BERT for Encoder architecture, but stacks and aggregates two of them for text and entities. This architecture could be understood as BERT for text + knowledge graphs
  application: Knowledge intensive related tasks that might benefit from knowledge graphs or entities such as entity recognition
  has source code: https://github.com/thunlp/ERNIE
  blog post: http://research.baidu.com/Blog/index-view?id=160
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Google, and University of Washington

- [RoBERTa](https://orkg.org/paper/R197288/R370866)

  ```yaml
  Title: RoBERTa: A Robustly Optimized BERT Pretraining Approach
  model family: BERT
  date created: 2019-07-01
  organization: Google, University of Washington
  innovation: The work introduced RoBERTa, an improved version of BERT, by optimizing design choices: extending training duration, removing the next sentence prediction objective, and dynamically altering the masking pattern. These modifications led RoBERTa to achieve state-of-the-art results on benchmarks like GLUE, RACE, and SQuAD, emphasizing the importance of refining pretraining strategies in Large Language Models.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling
  training corpus: Same as BERT + CC News + OpenWebText + Stories (~33B Tokens)
  optimizer: Adam optimizer
  number of parameters: 125M Base, and 356M Large
  maximum number of parameters (in million): 356
  extension: Extension of BERT with optimized training procedure and more data
  application: Same as BERT
  has source code: https://github.com/facebookresearch/fairseq/tree/main/examples/roberta, https://huggingface.co/docs/transformers/model_doc/roberta
  blog post: https://ai.facebook.com/blog/roberta-an-optimized-method-for-pretraining-self-supervised-nlp-systems/
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Salesforce

- [CTRL](https://orkg.org/paper/R370869)

  ```yaml
  Title: CTRL: A Conditional Transformer Language Model for Controllable Generation
  date created: 2019-09-01
  organization: Salesforce
  innovation: The main innovation of the work in the context of LLMs appears to involve advancements in model architecture, training techniques, and multitask learning to enhance the performance, efficiency, and ethical considerations of language models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 140 GB of text including: Wikipedia (En, De, Es, Fr), Project Gutenberg, 45 subreddits, OpenWebText2, Amazon Reviews, Europarl and UN data from WMT, question-answer pairs from ELI5, and the MRQA shared task3, which includes the Stanford Question Answering Dataset, NewsQA, TriviaQA, SearchQA, HotpotQA , and Natural Questions
  optimizer: Adagrad optimizer
  tokenization: fastBPE
  number of parameters: 1.63B
  maximum number of parameters (in million): 1630
  hardware used: Cloud TPUv3
  extension: model can generate text conditioned on control codes that specify domain, style, topics, dates, entities, relationships between entities, plot points, and task-related behavior
  application: Controllable text generation
  has source code: https://github.com/salesforce/ctrl, https://huggingface.co/docs/transformers/model_doc/ctrl
  blog post: https://blog.salesforceairesearch.com/introducing-a-conditional-transformer-language-model-for-controllable-generation/
  license: Open, BSD-3-Clause license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Deepmind

- [AlphaFold](https://orkg.org/paper/R370919)

  ```yaml
  Title: Highly accurate protein structure prediction with AlphaFold
  model family: SE(3)-Transformer
  date created: 2019-09-01
  organization: Deepmind
  innovation: The main innovation of "Highly accurate protein structure prediction with AlphaFold" is the creation of AlphaFold, a deep learning model that accurately predicts protein structures. This extends the capabilities of Large Language Models by showcasing their potential to solve complex scientific challenges beyond language-related tasks, marking a significant advancement in the intersection of machine learning and biology.
  pretraining architecture: Encoder
  pretraining task: Protein folding prediction of BERT using parameter sharing, which is much more efficient given the same number of parameters
  training corpus: 170,000 proteins from a public repository of protein sequences and structures
  number of parameters: b12M, Large = 18M, XLarge = 60M
  maximum number of parameters (in million): 60
  extension: The original Alphafold used a BERT-style transformer. The details of Alphafold’s Transformer are not known, but it is believed it is an extension of the SE(3)-Tranformer, a 3-D equivariant Transformer (see this blog post).
  application: Protein folding
  has source code: https://github.com/deepmind/alphafold
  blog post: https://www.deepmind.com/publications/highly-accurate-protein-structure-prediction-with-alphafold, https://fabianfuchsml.github.io/alphafold2/
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gopher](https://orkg.org/paper/R370933)

  ```yaml
  Title: Scaling Language Models: Methods, Analysis &amp; Insights from Training Gopher
  model family: GPT
  date created: 2021-12-01
  organization: Deepmind
  innovation: The paper ""Scaling Language Models: Methods, Analysis & Insights from Training Gopher"" emphasizes the benefits and limitations of scaling LLMs. It highlights significant performance advances with data quality and scale but notes uneven gains across tasks, especially in mathematical reasoning. The study also delves into the impact of scale on toxicity and bias in model outputs.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Massive Text (2.35 billion documents, or about 10.5 TB of text including Massive Web, Books, Github, News, C4, and Wikipedia.
  optimizer: Adam optimizer
  tokenization: sentencepiece
  number of parameters: 44M, 117M, 417M, 1.4B, 7.1B, and 280B
  maximum number of parameters (in million): 280000
  hardware used: TPUv3
  hardware information: We built our training and evaluation codebase with JAX and Haiku. In particular, we use JAX’s pmap transformation to efficiently express both data and model parallelism. We trained and evaluated all models on TPUv3 chips. The half-precision parameters and single-precision Adam state for Gopher occupy 2.5 TiB, which far exceeds the 16 GiB of memory available on each TPUv3 core. To address these memory concerns, we use optimiser state partitioning, model parallelism, and rematerialisation to partition the model state and reduce the activations so that they fit in TPU memory.
  extension: Same as GPT-2 but use RSNorm instead of LayerNorm and relative positional encoding rather than absolute
  application: Mostly Language Modeling and NLU, but also extensible like GPT
  blog post: https://www.deepmind.com/blog/language-modelling-at-scale-gopher-ethical-considerations-and-retrieval
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Chinchilla](https://orkg.org/paper/R370944/R370945)

  ```yaml
  Title: Training Compute-Optimal Large Language Models
  model family: GPT
  date created: 2022-03-01
  organization: Deepmind
  innovation: The paper "Training Compute-Optimal Large Language Models" introduces a methodology to optimally balance model size and training tokens under a fixed compute budget. The findings emphasize equal scaling of parameters and training tokens, highlighting the importance of high-quality dataset scaling. The research also underscores ethical concerns with training on vast datasets sourced from the web.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 1.4 trillion training tokens. Massive Text (2.35 billion documents, or about 10.5 TB of text including Massive Web, Books, Github, News, C4, and Wikipedia.
  optimizer: AdamW
  tokenization: a slightly modified SentencePiece (Kudo and Richardson, 2018) tokenizer that does not apply NFKC normalisation
  number of parameters: 70B
  maximum number of parameters (in million): 70000
  hardware used: TPUv4, TPUv3
  hardware information: All models in this analysis have been trained on TPUv3/TPUv4 with JAX and Haiku.
  extension: Same as Gopher but with optimizations to reduce model size and therefore training/inference time with equal or superior performance
  application: Same as Gopher/GPT3
  blog post: https://towardsdatascience.com/a-new-ai-trend-chinchilla-70b-greatly-outperforms-gpt-3-175b-and-gopher-280b-408b9b4510, https://medium.com/mlearning-ai/language-models-need-proper-training-c71484727f00
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GopherCite](https://orkg.org/paper/R370951)

  ```yaml
  Title: Teaching language models to support answers with verified quotes
  model family: Gopher
  date created: 2022-03-01
  organization: Deepmind
  innovation: GopherCite, in the context of large language models, is designed to support its answers with verified quotes from sources. It employs reinforcement learning with unique training techniques and can decline to answer questions if uncertain about the quality of its response. This approach differentiates it from other models by emphasizing evidence-backed answers and selective response generation.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Same as Gopher plus specific dataset generated in the RLHP process
  optimizer: AdaFactor
  tokenization: sentencepiece
  number of parameters: 280B
  maximum number of parameters (in million): 280000
  hardware used: TPUv3
  hardware information: shard the networks across 128 TPU v3 machines.
  extension: GopherCite is based on Gopher but adds a step using RLHP (Reinforcement Learning from Human Preferences) to learn whether not only a response is plausible but also supported
  application: Dialog systems, Q&A, general language generation tasks
  blog post: https://www.deepmind.com/blog/gophercite-teaching-language-models-to-support-answers-with-verified-quotes
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Flamingo](https://orkg.org/paper/R370960/R370961)

  ```yaml
  Title: Flamingo: a Visual Language Model for Few-Shot Learning
  model family: Chinchilla
  date created: 2022-04-01
  organization: Deepmind
  innovation: Flamingo is a Visual Language Model designed to bridge powerful pretrained vision-only and language-only models, allowing it to handle sequences of interleaved visual and textual data. It's trained on large-scale multimodal web corpora with interleaved text and images, enabling rapid adaptation to new tasks using few-shot learning. This approach allows Flamingo to outperform models fine-tuned on significantly more task-specific data.
  pretraining architecture: Decoder
  pretraining task: Log likelihood of text given some visual input
  training corpus: MultiModal MassiveWeb (M3W): 185 million images and 182 GB text + a number of text paired with image datasets: ALIGN + LTIP (Long Text & Image Pairs) = 312 million images, and VTP (Video & Text Pairs) = 27 million short videos (approximately 22 seconds on average)
  optimizer: AdamW
  number of parameters: 80B (largest)
  maximum number of parameters (in million): 80000
  hardware used: TPUv4
  hardware information: Our model and associated infrastructure were implemented using JAX and Haiku. All training and evaluation was performed on TPUv4 instances. The largest model containing 80 billion parameters is trained on 1536 chips for 15 days and sharded across 16 devices. Megatron type sharding is used to enable 16-way model parallelism for all Embedding / Self-Attention / Cross-Attention / FFW layers, while the NFNet vision layers were unsharded. ZeRO stage 1 is used to shard the optimizer state.
  extension: It uses a frozen textual language model (like Chinchilla) conditioned on the visual representation, which is encoded from a Normalizer-Free ResNet
  application: Text to image
  has source code: https://github.com/lucidrains/flamingo-pytorch
  blog post: https://medium.com/geekculture/3-overlooked-things-deepminds-flamingo-a-large-model-for-computer-vision-84cd9d2f738c, https://www.deepmind.com/blog/tackling-multiple-tasks-with-a-single-visual-language-model
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gato](https://orkg.org/paper/R370965/R370967)

  ```yaml
  Title: A Generalist Agent
  model family: “Control Transformers” (not per se a family, but grouping here those transformers that try to model more general control, RL-like, tasks)
  date created: 2022-05-01
  organization: Deepmind
  innovation: Gato is a multi-modal, multi-task agent inspired by Large Language Models, capable of handling diverse tasks like playing games, captioning images, and robotics using a single neural network. It employs a unique tokenization approach to process varied data types, from text to images. This innovation allows Gato to generalize across a vast range of tasks, setting a new standard in the realm of LLMs.
  pretraining architecture: Decoder
  pretraining task: CLM (where tokens are either text or agent actions)
  training corpus: 1.5T tokens including standard text (e.g. MassiveText), vision (e.g. ALIGN), and simulation environments (e.g. ALE Atari, or RGB Stacking Real Robot)
  optimizer: Adam optimizer
  tokenization: sentencepiece
  number of parameters: 79M, 364M, and 1.18B
  maximum number of parameters (in million): 1180
  extension: The standard decoder-only transformer architecture is preceded by an embedding layer that can embed text and images, plus add position encodings to add spatial information when applicable.
  application: Gato presents a generalizable agent that can be used beyond text to tasks such as playing Atari or controlling a robot arm.
  has source code: https://github.com/OrigamiDream/gato
  blog post: https://www.deepmind.com/blog/a-generalist-agent, https://www.deepmind.com/publications/a-generalist-agent
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Sparrow](https://orkg.org/paper/R370983)

  ```yaml
  Title: Improving alignment of dialogue agents via targeted human judgements
  model family: GPT
  date created: 2022-09-01
  organization: Deepmind
  innovation: Sparrow, developed by DeepMind, introduces innovations in the context of LLMs by utilizing targeted human judgments for alignment. It employs a unique approach of using a single external knowledge fragment for evidence and focuses on breaking down goals into detailed rules, enhancing the model's helpfulness and accuracy in responses. The model also integrates techniques like self-play, search, and fine-grained rules to shape its behavior.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning (SFT)
  training corpus: Same as Chinchilla + interactive data gathering with human annotators during the RLHF process
  optimizer: AdaFactor
  number of parameters: 70B
  maximum number of parameters (in million): 70000
  hardware used: TPUv3
  hardware information: shard the models across 64 TPU v3 machines
  extension: Starts from the Chinchilla 70B model but adds RLHF (Reinforcement Learning with Human Feedback). It also adds inline evidence a la GopherCite
  application: Dialog agents and general language generation applications like Q&A
  blog post: https://www.deepmind.com/blog/building-safer-dialogue-agents, https://medium.com/to-cut-a-long-paper-short/sparrow-improving-alignment-of-dialogue-agents-via-targeted-human-judgments-e0876402d800
  license: closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Facebook

- [BART](https://orkg.org/paper/R370871/R370873)

  ```yaml
  Title: BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension
  model family: BERT for encoder, GPT for Decoder
  date created: 2019-10-01
  organization: Facebook
  innovation: The main innovation of the work is the introduction of BART, a pre-training approach that combines bidirectional and auto-regressive modeling. BART excels in generating coherent text, making it particularly effective for tasks like summarization, leveraging denoising tasks for multi-task learning, and achieving state-of-the-art results in text generation, especially abstractive summarization.
  pretraining architecture: Encoder/Decoder
  pretraining task: denoising autoencoder
  training corpus: Same as RoBERTa (160Gb of news, books, stories, and web text)
  number of parameters: Base = 140M, Large = 400M. In general, roughly 10% larger than BART for equivalent architectures
  maximum number of parameters (in million): 400
  extension: It can be seen as a generalization of BERT and GPT in that it combines ideas from both in the encoder and decoder
  application: Mostly text generation but also some text understanding tasks
  has source code: https://huggingface.co/docs/transformers/model_doc/bart
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [XLM-RoBERTa](https://orkg.org/paper/R370881)

  ```yaml
  Title: Unsupervised Cross-lingual Representation Learning at Scale
  model family: RoBERTa
  date created: 2019-10-01
  organization: Facebook
  innovation: The main innovation of the work is the development of the XLM-R model, trained on data from 100 languages, achieving superior performance on cross-lingual tasks. The research highlights the challenges of scaling multilingual models and suggests that increasing model capacity can address some limitations. This approach is especially beneficial for low-resource languages.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling
  training corpus: Cleaned Common Crawl in 100 languages
  tokenization: sentencepiece
  number of parameters: Base = 270M Large = 550M
  maximum number of parameters (in million): 550
  hardware used: NVIDIA V100 (32GB) GPUs
  hardware information: train the XLM-R model for 1.5 Million updates on five-hundred 32GB Nvidia V100 GPUs with a batch size of 8192.
  extension: An extension of RoBERTa that introduces small parameter tuning insights in the context of multilingual applications
  application: Translation and other cross-lingual language tasks
  has source code: https://huggingface.co/docs/transformers/model_doc/xlm-roberta
  blog post: https://ai.meta.com/blog/-xlm-r-state-of-the-art-cross-lingual-understanding-through-self-supervision/
  research problem: Large Language Models (LLMs), transformer model
  ```

- [mBART](https://orkg.org/paper/R370887)

  ```yaml
  Title: Multilingual Denoising Pre-training for Neural Machine Translation
  model family: BART
  date created: 2020-01-01
  organization: Facebook
  innovation: mBART introduces a multilingual denoising pre-training method for neural machine translation using a sequence-to-sequence auto-encoder model. Unlike other models like XLM and MASS, mBART pre-trains both the encoder and decoder, making it more adaptable for translation tasks. The model's versatility is further showcased by its ability to handle various levels of multilinguality, from monolingual to 25 languages.
  pretraining architecture: Encoder/Decoder
  pretraining task: denoising autoencoder
  training corpus: CC25 Corpus includes 25 monolingual corpuses in different languages. Largest corpuses are English (300 GB) and Russian (280GB)
  optimizer: Adam optimizer
  tokenization: sentencepiece
  number of parameters: Same as BART
  hardware used: NVIDIA V100 (32GB) GPUs
  hardware information: The full model (including 25 languages) is trained on 256 Nvidia V100 GPUs (32GB) for 500K steps. The total batch size is around 128K tokens per GPU, matching the BART configuration.
  extension: mBART introduces a multilingual denoising pre-training method for neural machine translation using a sequence-to-sequence auto-encoder model. Unlike other models like XLM and MASS, mBART pre-trains both the encoder and decoder, making it more adaptable for translation tasks. The model's versatility is further showcased by its ability to handle various levels of multilinguality, from monolingual to 25 languages.
  application: Translation
  has source code: https://github.com/facebookresearch/fairseq/tree/main/examples/mbart, https://huggingface.co/docs/transformers/model_doc/mbart
  blog post: https://medium.com/syncedreview/facebook-ai-mbart-the-tower-of-babels-silicon-solution-610dfb494f98
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [HTLM](https://orkg.org/paper/R370922/R370923)

  ```yaml
  Title: HTLM: Hyper-Text Pre-Training and Prompting of Language Models
  model family: BART
  date created: 2021-07-01
  organization: Facebook
  innovation: The HTLM model's primary innovation is its ability to directly model hyper-text (HTML) from web crawls, enabling structured prompting and auto-prompting. This approach leverages the inherent structure of HTML for tasks like zero-shot summarization and offers improved performance and data efficiency compared to traditional Large Language Models.
  pretraining architecture: Encoder/Decoder
  pretraining task: denoising autoencoder
  training corpus: 23TB of simplified HTML extracted from CommonCrawl
  optimizer: Adam optimizer
  number of parameters: 400M
  maximum number of parameters (in million): 400
  hardware information: We trained our augmented BART model for a total of 330,000 steps on 256 GPUs with an effective batch size of 8192.
  extension: As opposed to BART, they don’t do sentence shuffling
  application: General purpose language model that allows structured HTML prompting
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

- [CM3](https://orkg.org/paper/R370939)

  ```yaml
  Title: CM3: A Causal Masked Multimodal Model of the Internet
  model family: HTLM
  date created: 2022-01-01
  organization: Facebook
  innovation: The CM3 model introduces a causally masked approach for generative modeling, blending the strengths of causal and masked language models. Trained on large-scale multi-modal documents, it can generate rich structured outputs and offers impressive zero-shot capabilities across text and image tasks. This innovation positions CM3 as a powerful advancement in the realm of Large Language Models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: CC-News, English Wikipedia
  optimizer: Adam optimizer
  number of parameters: 125M (small), 800M (small), 2.7B (medium) and 13B (large)
  maximum number of parameters (in million): 13000
  hardware used: NVIDIA A100 GPU, Nvidia V100 GPU
  hardware information: HTLM-Medium was trained on 240 V100 GPU for 28 days, while HTLM-Large was trained on 384 A100 GPU for 24 days.
  extension: This is somewhat similar to HTML in its use of structured training data. However, it is a different architecture and uses causal masking, which makes the model predict, at the end of the sequence, an entire missing span of text. It also includes image input via Vector Quantized Variational Autoencoding (VQ-VAE) tokens.
  application: Multimodal language model with the ability to do structured prompting, zero-shot captioning, image generation, and entity linking (via target text prediction of hyperlinks)
  blog post: https://lilianweng.github.io/posts/2022-06-09-vlm/
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

- [SeeKer](https://orkg.org/paper/R370953)

  ```yaml
  Title: Language Models that Seek for Knowledge: Modular Search & Generation for Dialogue and Prompt Completion
  model family: GPT (but can extend any family)
  date created: 2022-03-01
  organization: Facebook
  innovation: The main innovation of the model, SeeKeR, is its modular approach that combines internet search, knowledge generation, and response generation for more factual and up-to-date outputs. This method addresses the limitations of traditional large language models by ensuring accurate and current information in responses. SeeKeR outperforms existing models in open-domain knowledge-grounded conversations.
  pretraining architecture: Encoder/decoder or decoder only, depending on the base model it’s extending
  pretraining task: LM training, Dialogue training
  fine-tuning task: dialogue-based fine-tuning
  training corpus: Wizard of the Internet/Wikipedia, PersonaChat, Blended Skill Talk, Empatheic Dialogues, Multi-Session Chat, MS MARCO, Natural questions, SQuAD, TriviaQA
  optimizer: Adam optimizer
  number of parameters: SeeKeR Dialogue: 400M, 3B; SeeKeR LM: 365M, 762M, 1.5B, R2C2 BlenderBot: 400M, 3B
  hardware used: Nvidia V100 GPU
  hardware information: The SeeKeR language models were fine-tuned on all of the search, knowledge, and response tasks simultaneously, with training occurring on 32 V100 GPUs for around 17, 21, and 31 hours for the XL, Large, and Medium models, respectively., The SeeKeR 2.7B R2C2 model was fine-tuned on all of the search, knowledge, and dialogue response tasks simultaneously, with training occurring on 64 V100 GPUs for around 20 hours, SeeKeR 2.7B R2C2 was pre-trained on 128 V100 GPUs for approximately 25 days
  extension: SeeKer is an extension that can be applied to any Transformer architecture by introducing “search”, “knowledge”, and “response” modules that are introduced during pretraining
  application: Same as base models
  has source code: https://parl.ai/projects/seeker/
  license: the code is open sourced
  research problem: Large Language Models (LLMs), transformer model
  ```

- [OPT](https://orkg.org/paper/R370968/R370969)

  ```yaml
  Title: OPT: Open Pre-trained Transformer Language Models
  model family: GPT
  date created: 2022-05-01
  organization: Facebook
  innovation: The authors introduced OPT, a collection of auto-regressive language models ranging from 125M to 175B parameters, replicating GPT-3's performance. They applied the latest best practices in data curation and training efficiency and emphasized the importance of community collaboration for responsible LLM guidelines and ethical considerations.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 180B tokens = RoBERTa + the Pile + PushShift.io Reddit
  optimizer: AdamW
  tokenization: GPT-2 byte level BPE tokenizer
  number of parameters: 125M, 350M, 1.3B, 2.7B, 6.7B, 13B, 30B, 66B, and 175B
  maximum number of parameters (in million): 175000
  hardware used: A100-80GB GPU
  hardware information: training OPT-175B on 992 80GB A100 GPUs, reaching 147 TFLOP/s utilization per GPU. From this implementation, and from using the latest generation of NVIDIA hardware, we are able to develop OPT-175B using only 1/7th the carbon footprint of GPT-3.
  extension: Basically same architecture as GPT-3 but with some training improvements introduced in Megatron-LM
  application: Same as GPT-3
  has source code: https://github.com/facebookresearch/metaseq, https://huggingface.co/facebook/opt-350m
  blog post: https://ai.facebook.com/blog/democratizing-access-to-large-scale-language-models-with-opt-175b/
  license: MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [BlenderBot 3](https://orkg.org/paper/R370981)

  ```yaml
  Title: BlenderBot 3: a deployed conversational agent that continually learns to responsibly engage
  model family: GPT
  date created: 2022-08-01
  organization: Facebook
  innovation: BlenderBot 3 enhances its predecessor by grounding conversations with internet-based knowledge retrieval. It emphasizes fine-tuning with diverse datasets and incorporates advanced safety mechanisms, while also focusing on continual learning from public deployments.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 180B tokens = RoBERTa + the Pile + PushShift.io Reddit
  optimizer: Adam optimizer
  number of parameters: 3B, 30B and 175B
  maximum number of parameters (in million): 175000
  hardware used: NVIDIA V100 (32GB) GPUs, A100-40GB GPU
  hardware information: The 30B and 175B parameter BlenderBot 3 models were each trained for one epoch of the training data on 64 (30B) or 128 (175B) x 40gb A100 GPU, The 3B parameter BlenderBot 3 model was trained on 64 x 32gb V100 GPUs for 27k updates with a batch size of 64
  extension: BlenderBot 3 is based on a pre-trained OPT. It adds features needed for a dialog agent such as long-term memory or the ability to search the internet. It is also fine-tuned for some specific tasks given human feedback on them.
  application: same as GPT-3
  has source code: https://parl.ai/projects/bb3/, https://github.com/facebookresearch/ParlAI/blob/main/parlai/zoo/bb3/model_card.md, https://github.com/facebookresearch/ParlAI/blob/main/projects/bb3/agents/README.md
  blog post: https://ai.facebook.com/blog/blenderbot-3-a-175b-parameter-publicly-available-chatbot-that-improves-its-skills-and-safety-over-time/
  license: Limited, non-commercial, research only
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Microsoft

- [DialoGPT](https://orkg.org/paper/R370874)

  ```yaml
  Title: DialoGPT: Large-Scale Generative Pre-training for Conversational Response Generation
  model family: GPT
  date created: 2019-10-01
  organization: Microsoft
  innovation: The main innovation of this work is DialoGPT, a large language model designed for open-domain conversations. DialoGPT is trained on a Reddit dataset, allowing it to generate coherent responses in multi-turn dialogues and adapt to different conversational domains through fine-tuning. It addresses context handling, offensive content mitigation, and employs human evaluation to assess its performance and variants.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 140M Reddit conversations
  number of parameters: 117M, 345M and 762M
  maximum number of parameters (in million): 762
  hardware used: Nvidia V100 GPU
  hardware information: trained on 16 Nvidia V100 machines with NVLink.
  extension: GPT-2 architecture trained on dialog data
  application: Text generation in dialog settings
  has source code: https://github.com/microsoft/DialoGPT, https://huggingface.co/docs/transformers/model_doc/dialogpt
  blog post: https://huggingface.co/microsoft/DialoGPT-medium?text=Hey+my+name+is+Mariama%21+How+are+you%3F
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeBERTa](https://orkg.org/paper/R595016)

  ```yaml
  Title: Deberta: Decoding-enhanced bert with disentangled attention
  model family: BERT
  date created: 2020-06-01
  organization: Microsoft
  innovation: The DeBERTa model introduces a disentangled attention mechanism, representing each word with separate vectors for content and position. It also incorporates an Enhanced Mask Decoder for better prediction of masked tokens during pre-training. These innovations lead to improved efficiency and performance over models like BERT and RoBERTa.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling
  training corpus: For DeBERTa pre-training, we use Wikipedia (English Wikipedia dump; 12GB), BookCorpus (Zhu et al., 2015) 9 (6GB), OPENWEBTEXT (public Reddit content (Gokaslan & Cohen, 2019); 38GB) and STORIES (a subset of CommonCrawl (Trinh & Le, 2018); 31GB). The total data size after data deduplication (Shoeybi et al., 2019) is about 78GB.
  optimizer: Adam optimizer
  tokenization: byte pair encoding
  number of parameters: 100M (Base), 350M (Large), 700M (X-large), and 1.5B (XX-large)
  maximum number of parameters (in million): 1500
  hardware used: Nvidia V100 GPU
  hardware information: The base model of DeBERTa was trained on 4 DGX-2 machines equipped with 64 V100 GPUs. The training took 10 days to complete 1M training steps with a batch size of 2048. For the larger version of DeBERTa with 1.5 billion parameters (DeBERTa1.5B), the model was trained on a pre-training dataset of 160G. The training was conducted on a DGX-2 machine with 16 V100 GPUs.
  extension: Separate positional embedding vector independent from the content embedding using disentangled attention matrices for contents and relative positions
  application: Same as BERT
  has source code: https://github.com/microsoft/DeBERTa, https://huggingface.co/microsoft/deberta-v2-xxlarge, https://huggingface.co/microsoft/deberta-v2-xlarge, https://huggingface.co/microsoft/deberta-xlarge, https://huggingface.co/microsoft/deberta-large
  blog post: https://www.microsoft.com/en-us/research/blog/microsoft-deberta-surpasses-human-performance-on-the-superglue-benchmark/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Swin Transformer](https://orkg.org/paper/R370912)

  ```yaml
  Title: Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows
  model family: ViT
  date created: 2021-03-01
  organization: Microsoft
  innovation: The Swin Transformer introduces a hierarchical representation for visual elements of varying scales and achieves linear computational complexity by computing self-attention within non-overlapping, shifted windows. This design efficiently adapts the Transformer architecture for high-resolution images, making it a robust backbone for computer vision tasks. The shifted window approach enhances modeling power while ensuring lower latency.
  pretraining architecture: Encoder
  pretraining task: Same as ViT
  training corpus: Imagenet and Imagenet-22k
  optimizer: AdamW
  number of parameters: Swin-Tiny (29M), Swin-Small (50M), Swin-Base (88M), and Swin-Large (197M)
  maximum number of parameters (in million): 197
  hardware used: Nvidia V100 GPU
  extension: Extends ViT by replacing the standard multi-head self attention (MSA) module by a module based on shifted windows (Swin) allowing ViT-like architectures to generalize to higher resolution images
  application: Image (object detection, image classification..)
  has source code: https://github.com/microsoft/Swin-Transformer
  blog post: https://www.section.io/engineering-education/an-overview-of-swin-transformer/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Godel](https://orkg.org/paper/R371152)

  ```yaml
  Title: Godel: Large-scale pre-training for goal-directed dialog
  model family: T5, GPT
  date created: 2022-06-01
  organization: Microsoft
  innovation: The main innovation of the "Godel" model lies in its novel approach to integrating external knowledge into dialogue generation using a knowledge selection mechanism. This enables the model to produce contextually relevant and accurate responses by incorporating relevant information from external sources, enhancing the capabilities of LLMs in generating grounded and informed dialogues.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 147M dialog sessions for a total of 6B tokens from Reddit comment chains for DialoGPT. And grounded dialog corpora like DSTC7 Task 2 corpus, MS MARCO, UnifiedQA, and Schema-Guided Dialog.
  tokenization: Byte level BPE tokenizer
  number of parameters: 220M (base), 770M (large), and 175B (XL)
  maximum number of parameters (in million): 175000
  hardware used: Nvidia V100 GPU
  hardware information: GODEL_B and GODEL_L were trained on 16 Nvidia V100 machines, and GODEL_XL was trained with 128 Nvidia V100 GPUs.
  extension: In contrast with earlier models such as DialoGPT, GODEL leverages a new phase of grounded pre-training designed to better support adapting GODEL to a wide range of downstream dialog tasks that require information external to the current conversation (e.g., a database or document) to produce good responses.
  application: open-domain goal-directed dialog tasks such as knowledge-grounded response generation, task-oriented dialog, and conversational QA
  has source code: https://huggingface.co/microsoft/GODEL-v1_1-large-seq2seq?text=Hey+my+name+is+Mariama%21+How+are+you%3F, https://huggingface.co/microsoft/GODEL-v1_1-base-seq2seq?text=Hey+my+name+is+Julien%21+How+are+you%3F, https://github.com/microsoft/GODEL
  blog post: https://www.microsoft.com/en-us/research/blog/godel-combining-goal-oriented-dialog-with-real-world-conversations/
  license: MIT License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [E5](https://orkg.org/paper/R595021)

  ```yaml
  Title: Text Embeddings by Weakly-Supervised Contrastive Pre-training
  model family: BERT
  date created: 2022-12-01
  organization: Microsoft
  innovation: The paper introduces E5, a text embedding model trained contrastively using a curated dataset named CCPairs. A unique consistency-based filtering refines this dataset, ensuring high-quality training data. E5's efficiency allows it to match or outperform much larger models in various tasks.
  pretraining architecture: Encoder
  pretraining task: Contrastive pretraining
  fine-tuning task: Supervised fine-tuning (SFT)
  training corpus: Finetune on a combination of 3 datasets: NLI 6 (Natural Language Inference), MS-MARCO passage ranking dataset, and NQ (Natural Questions) dataset, CCPairs dataset by combining various semistructured data sources such as CommunityQA, Common Crawl and Scientific papers, and perform aggressive filtering with a consistency-based filter
  optimizer: AdamW
  number of parameters: 300M
  maximum number of parameters (in million): 300
  hardware used: Nvidia V100 GPU
  hardware information: takes {16; 32; 64} V100 GPUs and {1; 1; 2} days for the {small, base, large} models. To improve training efficiency and reduce GPU memory usage, we adopt mixed precision training and gradient checkpointing.
  extension: Fine-tunes BERT-based models to create text string embeddings optimized for semantic relatedness
  application: Text embeddings for semantic relatedness tasks such as text clustering or search retrieval
  has source code: https://huggingface.co/intfloat/e5-large-v2, https://huggingface.co/intfloat/e5-base-v2, https://huggingface.co/intfloat/e5-small-v2, https://github.com/microsoft/unilm/tree/master/e5
  blog post: https://blog.vespa.ai/simplify-search-with-multilingual-embeddings/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [WizardLM](https://orkg.org/paper/R609231)

  ```yaml
  Title: WizardLM: Empowering Large Language Models to Follow Complex Instructions
  model family: LLaMa
  date created: 2023-04-24
  organization: Microsoft
  innovation: The paper introduces the Evol-Instruct methodology, allowing Large Language Models (LLMs) to autonomously generate diverse instructional data. This innovation shifts away from traditional human-generated instructions, leading to more robust models. The resulting model, WizardLM, demonstrated superior performance, highlighting the effectiveness of this approach.
  pretraining architecture: Decoder
  fine-tuning task: supervized open-domain complex instruction finetuning
  training corpus: 250K instructions generated from OpenAI ChatGPT API auto-generated based on the Evol-Instruct method
  optimizer: Adam optimizer
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: Nvidia V100 GPU
  hardware information: train our model on 8 V100 GPUs with Deepspeed Zero-3 for 70 hours on 3 epochs.
  extension: Evol-Instruct
  application: assistant in foundational NLP tasks such as reasoning or multi-domain and multi-genre QA, code generation, etc.
  has source code: https://github.com/nlpxucan/WizardLM
  blog post: https://medium.com/@preangelleo/wizardlm-enhancing-large-language-models-with-ai-evolved-instructions-7fd4425afe80
  license:  Non-commercial license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [WizardMath](https://orkg.org/paper/R609258)

  ```yaml
  Title: WizardMath: Empowering Mathematical Reasoning for Large Language Models via Reinforced Evol-Instruct
  model family: LLaMa
  date created: 2023-04-24
  organization: Microsoft
  innovation: The main innovation of WizardMath in the context of Large Language Models (LLMs) is its enhanced mathematical reasoning capabilities. Through a case study, the model demonstrated its ability to solve complex problems using step-by-step reasoning, showcasing its advancement over other LLMs in mathematical tasks.
  pretraining architecture: Decoder
  fine-tuning task: Reinforcement Learning from Evol-Instruct Feedback
  training corpus: To enhance the model’s ability to adhere to the neural and diverse instructions, 1.5k open-domain conversations from WizardLM’s training data are sampled and merged  with above math corpus as the final supervized finetuning training data, few-shot re-generate 15k answers for GSM8k and MATH with an Alpha version of WizardLM 70B model to produce solutions in a step-by-step format, then find out those with a correct answer, and use this data to finetune base Llama model, evolve the original math (GSM8k + MATH) instructions by 8 turns, increasing the data size from 15k to 96k
  number of parameters: 7B, 13B, and 70B
  maximum number of parameters (in million): 70000
  extension: it  enhances the mathematical reasoning abilities for open-source pretrained large language model Llama-2
  application: surpasses all other open-source LLMs by a substantial margin in terms of mathematical reasoning, including Llama-2 70B, Llama-1 65B, Falcon-40B, MPT-30B8, Baichuan-13B Chat and ChatGLM2 12B on both GSM8k and MATH.
  has source code: https://github.com/nlpxucan/WizardLM
  blog post: https://ollama.ai/blog/wizardmath-examples
  license:  Non-commercial license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Orca](https://orkg.org/paper/R609298)

  ```yaml
  Title: Orca: Progressive learning from complex explanation traces of gpt-4
  model family: LLaMa
  date created: 2023-06-05
  organization: Microsoft
  innovation: The main innovation of the Orca model is Explanation Tuning, which leverages detailed explanations rather than just input-response pairs for training. This approach enhances the model's reasoning capabilities, using system instructions from GPT-4 and ChatGPT as a teaching assistant for generating explanations.
  pretraining architecture: Decoder
  fine-tuning task: Explanation tuning
  training corpus: the Flan 2022 Collection with its extensive public assortment of tasks and instructions, ⟨query, response⟩ pairs augmented with detailed responses from GPT-4 that explain the reasoning process of the teacher as it generates the response
  tokenization: LLaMA Byte Pair Encoding (BPE)
  number of parameters: 13B
  maximum number of parameters (in million): 13000
  hardware used: A100-80GB GPU
  hardware information: trained Orca on 20 NVIDIA A100 GPUs with 80GB memory. It took 160 hours to train Orca on FLAN-5M (ChatGPT augmentations) for 4 epochs, and 40 hours to continue training on FLAN-1M (GPT-4 augmentations) for the same number of epochs.
  extension: finetuning on complex explanation traces obtained from GPT-4
  application: various NLP tasks including Bio Olympiad, Forming Inequalities, Counterfactual Question Answering, Compound Interest Problems, Spatial Reasoning, Commonsense Question Answering, Hallucination, Quadratic Equation Solving, Meeting Transcript Processing
  blog post: https://www.microsoft.com/en-us/research/publication/orca-progressive-learning-from-complex-explanation-traces-of-gpt-4/
  license:  Non-commercial license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [WizardCoder](https://orkg.org/paper/R609227)

  ```yaml
  Title: WizardCoder: Empowering Code Large Language Models with Evol-Instruct
  model family: StarCoder
  date created: 2023-06-14
  organization: Microsoft
  innovation: The paper introduces WizardCoder, a model that empowers Code Large Language Models with complex instruction fine-tuning using the Evol-Instruct method tailored for code. This innovation allows WizardCoder to surpass other open-source Code LLMs and even outperform major closed LLMs on key benchmarks. The model fills a gap in the field by emphasizing instruction fine-tuning specifically for the code domain.
  pretraining architecture: Decoder
  fine-tuning task: supervized complex code-based instruction finetuning
  training corpus: initialized with the 20K instruction-following dataset called Code Alpaca, the Evol-Instruct technique is iteratively applied on this dataset consisting of 20,000 samples to produce evolved data. After each round of data evolution, the evolved data is merged from all previous rounds with the original dataset to finetune StarCoder
  number of parameters: 1B, 3B, 7B, 13B, 15B, and 34B
  maximum number of parameters (in million): 34000
  extension: Code Evol-Instruct
  application: code understanding, code generation, instruction fine-tuning for code tasks, tested on benchmarks (HumanEval, HumanEval+, MBPP, DS-1000), generating accurate code responses with clear explanations.
  has source code: https://github.com/nlpxucan/WizardLM
  license:  Non-commercial license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [phi-1.5](https://arxiv.org/abs/2309.05463)

  ```yaml
  Title: Textbooks Are All You Need II: phi-1.5 technical report
  model family: Phi
  date created: 2023-09-11
  organization: Microsoft
  innovation: A 1.3B model trained almost entirely on synthetically generated, textbook-quality data that matches models ten times its size on common-sense reasoning benchmarks.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: About 30B tokens, almost exclusively synthetically generated textbook-style data
  optimizer: Adam
  tokenization: Tokenizer of codegen-mono
  number of parameters: 1.3B
  maximum number of parameters (in million): 1300
  extension: phi-1.5-web
  application: Common-sense reasoning, language understanding, basic coding
  has source code: https://huggingface.co/microsoft/phi-1_5
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Orca 2](https://arxiv.org/abs/2311.11045)

  ```yaml
  Title: Orca 2: Teaching Small Language Models How to Reason
  model family: Llama
  date created: 2023-11-18
  organization: Microsoft
  innovation: Teaches small models several reasoning strategies and when to use each one, instead of having them imitate a larger model's answers.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (fine-tuning of Llama 2)
  fine-tuning task: Supervised fine-tuning with progressive learning
  training corpus: FLAN-v2, Orca 1 data and about 817K new Orca 2 training instances
  number of parameters: 7B, 13B
  maximum number of parameters (in million): 13000
  application: Reasoning, reading comprehension, research on small models
  has source code: https://huggingface.co/microsoft/Orca-2-13b
  license: Microsoft Research License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Phi-3](https://arxiv.org/abs/2404.14219)

  ```yaml
  Title: Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone
  model family: Phi
  date created: 2024-04-22
  organization: Microsoft
  innovation: Small models trained on heavily filtered public web data and synthetic data; the 3.8B phi-3-mini rivals Mixtral 8x7B and GPT-3.5 on benchmarks while being small enough to run locally on a phone.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 3.3T tokens (mini) and 4.8T tokens (small, medium) of heavily filtered web data and synthetic data
  tokenization: Llama 2 tokenizer, vocabulary of 32,064
  number of parameters: 3.8B (mini), 7B (small), 14B (medium)
  maximum number of parameters (in million): 14000
  extension: 128K-context variants, phi-3.5-MoE (16 x 3.8B, 6.6B active), phi-3.5-Vision
  application: On-device and low-latency assistants
  has source code: https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
  blog post: https://azure.microsoft.com/en-us/blog/introducing-phi-3-redefining-whats-possible-with-slms/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Phi-4](https://arxiv.org/abs/2412.08905)

  ```yaml
  Title: Phi-4 Technical Report
  model family: Phi
  date created: 2024-12-12
  organization: Microsoft
  innovation: A 14B model whose training centres on high-quality synthetic data; unlike earlier Phi models, which mostly distilled GPT-4, phi-4 substantially surpasses its teacher on STEM-focused question answering.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 9.8T tokens mixing synthetic data with filtered web content, licensed books and code repositories
  tokenization: tiktoken, padded vocabulary of 100,352
  number of parameters: 14B
  maximum number of parameters (in million): 14000
  hardware used: 1,920 NVIDIA H100-80G GPUs
  hardware information: Trained for 21 days (model card); context extended from 4K to 16K during midtraining.
  application: Reasoning, mathematics and STEM question answering
  has source code: https://huggingface.co/microsoft/phi-4
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Phi-4-mini](https://arxiv.org/abs/2503.01743)

  ```yaml
  Title: Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs
  model family: Phi
  date created: 2025-03-03
  organization: Microsoft
  innovation: A 3.8B model trained on high-quality web and synthetic data with a 200K vocabulary and grouped-query attention; its multimodal sibling adds vision and speech through modality-specific LoRA adapters, leaving the language model frozen.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning, reasoning enhancement (Phi-4-mini-reasoning)
  training corpus: 5 trillion tokens of filtered web and synthetic data
  tokenization: Vocabulary of 200K
  number of parameters: 3.8B (Phi-4-multimodal 5.6B)
  maximum number of parameters (in million): 5600
  extension: Phi-4-multimodal, Phi-4-mini-reasoning
  application: Math, coding, reasoning, multilingual chat, vision and speech
  has source code: https://huggingface.co/microsoft/Phi-4-mini-instruct
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285)

  ```yaml
  Title: BitNet b1.58 2B4T Technical Report
  model family: BitNet
  date created: 2025-04-16
  organization: Microsoft
  innovation: The first open native 1-bit language model at the 2-billion-parameter scale: its weights are trained at 1.58 bits rather than compressed afterwards, giving similar quality to full-precision models of its size with far less memory and energy.
  pretraining architecture: Decoder with BitLinear layers
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 4 trillion tokens
  tokenization: Byte-level BPE, vocabulary of 128,256
  number of parameters: 2B
  maximum number of parameters (in million): 2000
  application: Efficient text generation on CPUs and edge devices
  has source code: https://github.com/microsoft/BitNet, https://huggingface.co/microsoft/bitnet-b1.58-2B-4T
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Phi-4-reasoning](https://arxiv.org/abs/2504.21318)

  ```yaml
  Title: Phi-4-reasoning Technical Report
  model family: Phi
  date created: 2025-04-30
  organization: Microsoft
  innovation: A 14B reasoning model fine-tuned from Phi-4 on carefully selected teachable prompts with reasoning traces generated by o3-mini; the plus variant adds a short phase of outcome-based reinforcement learning.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of Phi-4)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO, plus variant)
  training corpus: Over 1.4 million prompt-response pairs, 8.3 billion unique tokens
  optimizer: AdamW
  number of parameters: 14B
  maximum number of parameters (in million): 14000
  hardware used: NVIDIA H100 GPUs
  hardware information: The reinforcement learning phase ran on 32 GPUs.
  extension: Phi-4-reasoning-plus
  application: Mathematics, science, coding, planning
  has source code: https://huggingface.co/microsoft/Phi-4-reasoning, https://huggingface.co/microsoft/Phi-4-reasoning-plus
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Sigma-MoE-Tiny](https://arxiv.org/abs/2512.16248)

  ```yaml
  Title: Sigma-MoE-Tiny Technical Report
  model family: Sigma-MoE
  date created: 2025-12-18
  organization: Microsoft
  innovation: Pushes sparsity to the limit by activating one expert out of up to 96 per layer, with a schedule that sparsifies gradually to keep the experts evenly used during training.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning
  optimizer: AdamW
  number of parameters: 20B total, 0.5B activated
  maximum number of parameters (in million): 20000
  hardware used: NVIDIA A100-40GB GPUs
  application: Text generation, research on sparse models
  has source code: https://github.com/microsoft/ltp-megatron-lm
  blog post: https://qghuxmu.github.io/Sigma-MoE-Tiny
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Aion 1.0 Instruct](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B)

  ```yaml
  Title: Aion 1.0 Instruct (model card)
  model family: Aion
  date created: 2026-11-18
  organization: Microsoft
  innovation: The successor to Phi Silica as the language model built into Windows, published as open weights ahead of its rollout so that developers can test it.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning, safety alignment
  training corpus: Extension of the Phi Silica training data, with new synthetic data; about 6% multilingual
  number of parameters: 2.3B
  maximum number of parameters (in million): 2300
  application: On-device summarization, rewriting, chat
  has source code: https://github.com/microsoft/Aion-Instruct-Preview-Sample, https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Huggingface

- [DistilBERT](https://orkg.org/paper/R370876/R370877)

  ```yaml
  Title: DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter
  model family: BERT
  date created: 2019-10-01
  organization: Huggingface
  innovation: The main innovation of this work is the creation of DistilBERT, a smaller language model derived from BERT using knowledge distillation during pre-training. It retains 97% of BERT's performance while being 40% smaller and 60% faster, making it efficient for on-device tasks and resource-constrained environments, thus addressing challenges related to large-scale language models' deployment.
  pretraining architecture: Encoder
  pretraining task: Masked Language Modeling, Next Sentence Prediction
  training corpus: Same as BERT
  number of parameters: 66M
  maximum number of parameters (in million): 66
  hardware used: Nvidia V100 GPU
  hardware information: DistilBERT was trained on 8 16GB V100 GPUs for approximately 90 hours.
  extension: Compressed version of BERT using distillation, which is much more efficient given the same number of parameters
  application: Same as BERT
  has source code: https://huggingface.co/docs/transformers/model_doc/distilbert
  blog post: https://medium.com/huggingface/distilbert-8cf3380435b5
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Zephyr](https://arxiv.org/abs/2310.16944)

  ```yaml
  Title: Zephyr: Direct Distillation of LM Alignment
  model family: Mistral
  date created: 2023-10-25
  organization: Huggingface
  innovation: Showed that a 7B chat model can be aligned without human annotation, by applying Direct Preference Optimization to responses ranked by a stronger teacher model.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of Mistral 7B)
  fine-tuning task: Distilled supervised fine-tuning, distilled Direct Preference Optimization
  training corpus: UltraChat, UltraFeedback
  optimizer: AdamW
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: NVIDIA A100 80GB GPUs
  hardware information: Experiments ran on 16 GPUs and typically took 2 to 4 hours.
  application: Chat
  has source code: https://github.com/huggingface/alignment-handbook, https://huggingface.co/HuggingFaceH4/zephyr-7b-beta
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [SmolLM2](https://arxiv.org/abs/2502.02737)

  ```yaml
  Title: SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model
  model family: SmolLM
  date created: 2025-02-04
  organization: Huggingface
  innovation: A 1.7B model overtrained on about 11 trillion tokens with a multi-stage data mix, together with new open datasets (FineMath, Stack-Edu and SmolTalk) created where existing ones fell short.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: About 11 trillion tokens mixing web text with specialised mathematics, code and instruction data
  optimizer: AdamW
  number of parameters: 135M, 360M, 1.7B
  maximum number of parameters (in million): 1700
  hardware used: 256 NVIDIA H100 GPUs
  hardware information: Trained with the nanotron framework.
  extension: SmolLM2-Instruct
  application: On-device text generation
  has source code: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)

  ```yaml
  Title: SmolLM3: smol, multilingual, long-context reasoner (blog post and model card)
  model family: SmolLM
  date created: 2025-07-08
  organization: Huggingface
  innovation: A fully open 3B model, with its data mixture and training configurations published, that can switch extended thinking on or off, natively supports six languages and handles up to 128K tokens of context.
  pretraining architecture: Decoder with grouped-query attention, rotary embeddings omitted in every fourth layer (NoPE)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Anchored Preference Optimization
  training corpus: 11.2T tokens of web, code, mathematics and reasoning data, plus mid-training on 140B reasoning tokens
  optimizer: AdamW
  number of parameters: 3B
  maximum number of parameters (in million): 3000
  hardware used: NVIDIA H100 GPUs
  hardware information: Trained on 384 GPUs.
  extension: SmolLM3-3B-Base
  application: Multilingual chat, reasoning, tool use on limited hardware
  has source code: https://github.com/huggingface/smollm, https://huggingface.co/HuggingFaceTB/SmolLM3-3B
  blog post: https://huggingface.co/blog/smollm3
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Google, and Imperial College London

- [Pegasus](https://orkg.org/paper/R370884/R370885)

  ```yaml
  Title: PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization
  model family: Transformer
  date created: 2019-12-01
  organization: Google, Imperial College London
  innovation: PEGASUS introduces a novel pre-training objective called Gap Sentence Generation (GSG), where "important" sentences are removed from a document and the model is trained to regenerate them. The method of selecting these principal sentences is based on their relevance to the entire document, measured using the ROUGE1-F1 score. This unique approach tailors the model for abstractive summarization, achieving state-of-the-art performance on various tasks.
  pretraining architecture: Encoder/Decoder
  pretraining task: DAE (more concretely GSG) and MLM
  training corpus: C4 (750GB) + HugeNews (3.8 TB)
  optimizer: Adam optimizer
  tokenization: sentencepiece
  number of parameters: Base = 223M Large = 568M
  maximum number of parameters (in million): 568
  extension: PEGASUS introduces a novel pre-training objective called Gap Sentence Generation (GSG), extending vanilla Transformers, where "important" sentences are removed from a document and the model is trained to regenerate them. The method of selecting these principal sentences is based on their relevance to the entire document, measured using the ROUGE1-F1 score. This unique approach tailors the model for abstractive summarization, achieving state-of-the-art performance on various tasks.
  application: abstractive text summarization
  has source code: https://github.com/google-research/pegasus, https://huggingface.co/docs/transformers/model_doc/pegasus
  blog post: https://ai.googleblog.com/2020/06/pegasus-state-of-art-model-for.html
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Google, and Stanford

- [ELECTRA](https://orkg.org/paper/R370890/R370891)

  ```yaml
  Title: ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators
  model family: BERT
  date created: 2020-03-01
  organization: Google, Stanford
  innovation: ELECTRA introduces a novel pre-training task called "replaced token detection" where, instead of masking tokens like in BERT, input tokens are replaced with plausible alternatives from a generator network. The model then acts as a discriminator, predicting if each token was replaced or original. This approach is more computationally efficient than traditional Masked Language Modeling (MLM) and offers superior performance, especially for smaller models.
  pretraining architecture: Encoder
  pretraining task: replaced token detection
  training corpus: Same as BERT except for Large with is same as XLNet
  number of parameters: Small = 14M, Base = 110M, Large = 335M
  maximum number of parameters (in million): 335
  hardware used: TPUv3, Nvidia V100 GPU
  hardware information: ELECTRA-SMALL trained for 4days on 1 V100 GPU. ELECTRA-Base trained for 4d on 16 TPUv3s.
  extension: Applied new training techniques including Replaced Token Detection
  application: Same as BERT
  has source code: https://github.com/google-research/electra, https://huggingface.co/docs/transformers/model_doc/electra
  blog post: https://sh-tsang.medium.com/brief-review-electra-pre-training-text-encoders-as-discriminators-rather-than-generators-9568050d3a86
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### NVidia

- [Megatron](https://orkg.org/paper/R370895/R370896)

  ```yaml
  Title: Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism
  model family: T5, BERT, GPT
  date created: 2020-03-01
  organization: NVidia
  innovation: Megatron-LM introduces an efficient intra-layer model parallelism approach for training large transformer models. Implemented seamlessly in PyTorch without custom modifications, it allows for the training of models with billions of parameters, achieving state-of-the-art results on datasets like WikiText103 and LAMBADA. This innovation pushes the boundaries of Large Language Models, offering a scalable solution for the research community.
  pretraining architecture: Encoder or Decorder, depending on the base model
  pretraining task: Same as base model
  training corpus: Original paper uses an aggregate dataset consisting of Wikipedia), CC-Stories), RealNews, and OpenWebtext
  number of parameters: 8.3B (GPT-like), 3.9B (BERT-like)
  maximum number of parameters (in million): 8300
  hardware used: Tesla V100 (32GB) GPU
  hardware information: Their experiments use up to 32 DGX-2H servers (a total of 512 Tesla V100 SXM3 32GB GPUs). Our infrastructure is optimized for multi-node deep learning applications, with 300 GB/sec bandwidth between GPUs inside a server via NVSwitch and 100 GB/sec of interconnect bandwidth between servers using 8 InfiniBand adapters per server.
  extension: Megatron is a family of models that extend previously known architectures (namely GPT-2 and BERT originally, but also T5 more recently) by introducing model parallelism primitives. In the case of BERT, the authors also replace the next sentence prediction head with sentence order prediction and use whole word n-gram masking.
  application: Same as base model
  has source code: https://github.com/NVIDIA/Megatron-LM
  blog post: https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/, https://huggingface.co/blog/megatron-training
  license: Limited, Non-commercial usage
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Megatron-Turing NLG](https://orkg.org/paper/R370987/R370988)

  ```yaml
  Title: Using DeepSpeed and Megatron to Train Megatron-Turing NLG 530B, A Large-Scale Generative Language Model
  model family: GPT
  date created: 2021-10-01
  organization: NVidia
  innovation: The Megatron-Turing NLG 530B (MT-NLG) is the largest monolithic language model trained to date with 530 billion parameters. It was developed using advanced 3D parallelism techniques, a collaboration between NVIDIA Megatron-LM and Microsoft DeepSpeed. The model showcases superior in-context learning capabilities and sets new benchmarks in zero-shot and few-shot learning.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: The Pile (800GB dataset) + 2 Common Crawl snapshots
  number of parameters: 530B
  maximum number of parameters (in million): 530000
  hardware used: A100-80GB GPU
  hardware information: Model training is done with mixed precision using 16-bit bfloat on NVIDIA’s Selene  supercomputer with 560 DGX A100 nodes. Each cluster node has 8 NVIDIA 80-GB A100 GPUs, connected to each other by NVLink and NVSwitch. Each node has eight NVIDIA Mellanox 200Gbps HDR Infiniband HCAs for application communication, with an additional two HCAs per node for dedicated storage. The nodes are connected in a three-level (leaf, spine, core) fat-tree topology with 850 switches. The cluster uses an all-NVME shared parallel filesystem for high-performance data access and storage. 
  extension: Uses parallelization similar to Megatron to train a LM double the size of GPT-3
  application: Language generation and others (similar to GPT-3)
  blog post: https://developer.nvidia.com/megatron-turing-natural-language-generation, https://developer.nvidia.com/blog/using-deepspeed-and-megatron-to-train-megatron-turing-nlg-530b-the-worlds-largest-and-most-powerful-generative-language-model/
  license: Limited, Non-commercial usage
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Global Context ViT](https://orkg.org/paper/R370971)

  ```yaml
  Title: Global Context Vision Transformers
  model family: ViT
  date created: 2022-06-01
  organization: NVidia
  innovation: The Global Context Vision Transformer (GC ViT) introduces a hierarchical structure optimized for compute and parameter efficiency. It employs global query tokens for capturing contextual information and a novel downsampling module with Fused MB-Conv blocks to enhance inter-channel dependencies. These innovations lead to state-of-the-art performance across various computer vision tasks.
  pretraining architecture: Encoder
  pretraining task: Image Classification
  training corpus: Imagenet-1K and other task dependent dataasets
  optimizer: AdamW
  number of parameters: 90M
  maximum number of parameters (in million): 90
  hardware used: NVIDIA A40 GPU, NVIDIA A100 GPU
  hardware information: Object detection and instance segmentation models as well as semantic segmentation models were trained using one computational node with 8 NVIDIA A40 GPUs using a total batch size of 16, hence a batch size of 2 per GPU., For image classification, GC ViT models were trained using four computational nodes with 32 NVIDIA A100 GPUs
  extension: hierarchical ViT architecture consisting of local and global self-attention modules
  application: image generation
  has source code: https://github.com/NVlabs/GCVit
  blog post: https://towardsdatascience.com/global-context-vision-transformers-nvidias-new-sota-image-model-2923bdaf438e
  license: Limited, non-commercial license CC-BY-NC-SA-4.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Nemotron-4 340B](https://arxiv.org/abs/2406.11704)

  ```yaml
  Title: Nemotron-4 340B Technical Report
  model family: Nemotron
  date created: 2024-06-17
  organization: NVidia
  innovation: Open-access 340B base, instruct and reward models; over 98% of the data used for alignment was synthetically generated, and the synthetic data generation pipeline is released for training smaller models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Reward-aware Preference Optimization
  training corpus: 9 trillion tokens of high-quality data
  tokenization: SentencePiece
  number of parameters: 340B
  maximum number of parameters (in million): 340000
  hardware used: 768 DGX H100 nodes (8 H100 80GB GPUs each)
  hardware information: Sized to fit on a single DGX H100 with 8 GPUs when deployed in FP8 precision.
  extension: Nemotron-4-340B-Instruct, Nemotron-4-340B-Reward
  application: Synthetic data generation, chat
  has source code: https://huggingface.co/nvidia/Nemotron-4-340B-Base
  blog post: https://blogs.nvidia.com/blog/nemotron-4-synthetic-data-generation-llm-training/
  license: NVIDIA Open Model License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Hymba](https://arxiv.org/abs/2411.13676)

  ```yaml
  Title: Hymba: A Hybrid-head Architecture for Small Language Models
  model family: Hymba
  date created: 2024-11-20
  organization: NVidia
  innovation: Runs attention heads and state space model heads in parallel inside each layer, so attention handles precise recall and the SSM heads summarise context; learnable meta tokens and cross-layer key-value sharing keep the cache small.
  pretraining architecture: Hybrid decoder with parallel attention and Mamba heads
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 1.5T tokens
  number of parameters: 125M, 350M, 1.5B
  maximum number of parameters (in million): 1500
  extension: Hymba-1.5B-Instruct
  application: Efficient small-scale text generation, on-device assistants
  has source code: https://huggingface.co/nvidia/Hymba-1.5B-Base
  license: NVIDIA Open Model License
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

- [Nemotron-H](https://arxiv.org/abs/2504.03624)

  ```yaml
  Title: Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models
  model family: Nemotron
  date created: 2025-04-04
  organization: NVidia
  innovation: Replaces most self-attention layers with Mamba layers to give up to three times faster inference than similarly sized Transformers at equal accuracy; trained with FP8, and compressed from 56B to 47B by pruning and distillation.
  pretraining architecture: Hybrid Mamba-Transformer decoder
  pretraining task: Causal language modeling
  training corpus: Up to 20 trillion tokens of curated and synthetic data
  number of parameters: 8B, 47B, 56B
  maximum number of parameters (in million): 56000
  hardware used: 6,144 NVIDIA H100 GPUs (56B model)
  extension: Nemotron-H-47B (pruned and distilled)
  application: Text generation, long-context inference
  has source code: https://huggingface.co/nvidia/Nemotron-H-56B-Base-8K
  license: NVIDIA Internal Scientific Research and Development Model License
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

- [Llama-Nemotron](https://arxiv.org/abs/2505.00949)

  ```yaml
  Title: Llama-Nemotron: Efficient Reasoning Models
  model family: Nemotron
  date created: 2025-05-02
  organization: NVidia
  innovation: Open reasoning models derived from Llama 3.1 and 3.3 through neural architecture search (Puzzle), distillation and reinforcement learning, with a switch that turns detailed reasoning on or off at inference.
  pretraining architecture: Decoder (architecture optimised by neural architecture search)
  pretraining task: Knowledge distillation, continued pre-training
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO), preference optimization
  training corpus: Distillation mix of 40B to 65B tokens plus 88B tokens of continued training (Ultra)
  optimizer: Adam
  tokenization: Llama 3 tokenizer
  number of parameters: 8B (Nano), 49B (Super), 253B (Ultra)
  maximum number of parameters (in million): 253000
  hardware used: NVIDIA H100 GPUs
  hardware information: LN-Ultra fits on a single 8xH100 node for inference.
  extension: LN-Nano, LN-Super, LN-Ultra
  application: Reasoning, math, coding, chat, tool use
  has source code: https://huggingface.co/nvidia/Llama-3_1-Nemotron-Ultra-253B-v1
  license: NVIDIA Open Model License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Nemotron Nano 2](https://arxiv.org/abs/2508.14444)

  ```yaml
  Title: NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model
  model family: Nemotron
  date created: 2025-08-20
  organization: NVidia
  innovation: A reasoning model made by pre-training a 12B hybrid and then pruning and distilling it to 9B, so that 128K-token contexts fit on a single A10G GPU; up to 6 times the throughput of Qwen3-8B at similar or better accuracy.
  pretraining architecture: Hybrid Mamba-Transformer decoder
  pretraining task: Causal language modeling, knowledge distillation
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO and RLHF), Direct Preference Optimization
  training corpus: 20 trillion tokens
  number of parameters: 9B, 12B
  maximum number of parameters (in million): 12000
  extension: Nemotron-Nano-9B-v2, Nemotron-Nano-12B-v2-Base
  application: Reasoning, chat, tool use
  has source code: https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2
  license: NVIDIA Open Model License
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

- [Nemotron 3 Nano](https://arxiv.org/abs/2512.20848)

  ```yaml
  Title: Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning
  model family: Nemotron
  date created: 2025-12-23
  organization: NVidia
  innovation: The smallest Nemotron 3 model adds a Mixture-of-Experts to the hybrid Mamba-Transformer design, activates only 3.2B parameters and supports contexts of up to 1M tokens, with up to 3.3 times the throughput of similar open models.
  pretraining architecture: Hybrid Mamba-Transformer decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO across many environments, RLHF)
  training corpus: 25 trillion tokens
  optimizer: AdamW
  number of parameters: 31.6B total, 3.2B activated
  maximum number of parameters (in million): 31600
  hardware used: NVIDIA H100 GPUs
  application: Agents, reasoning, chat, long-context tasks
  has source code: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16
  license: NVIDIA Nemotron Open Model License
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

- [Nemotron 3 Ultra](https://arxiv.org/abs/2606.15007)

  ```yaml
  Title: Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning
  model family: Nemotron
  date created: 2026-06-12
  organization: NVidia
  innovation: Open hybrid Mamba-Transformer Mixture-of-Experts model using LatentMoE, multi-token prediction and NVFP4 pre-training, with a 1M-token context and reasoning budget control for agentic reasoning.
  pretraining architecture: Hybrid Mamba-Transformer decoder with Mixture-of-Experts (LatentMoE)
  pretraining task: Causal language modeling, Multi-token prediction
  fine-tuning task: Supervised fine-tuning, multi-environment Reinforcement Learning with Verifiable Rewards, Multi-teacher On-Policy Distillation
  training corpus: 20 trillion text tokens (15T diverse, then 5T high-quality)
  number of parameters: 550B total, 55B active
  maximum number of parameters (in million): 550000
  hardware information: Pre-trained in NVFP4 precision.
  application: Agentic reasoning, long-context tasks
  has source code: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16
  license: OpenMDW License 1.1
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Nemotron 3.5 Super and Lightning](https://arxiv.org/abs/2610.38095)

  ```yaml
  Title: Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI
  model family: Nemotron
  date created: 2026-08-11
  organization: NVidia
  innovation: Efficient agent models distilled from the next larger Nemotron 3 model; Super understands images and video and beats Nemotron 3 Ultra on SWE-bench Pro with about 4.6 times fewer active parameters.
  pretraining architecture: Hybrid Mamba-Transformer decoder, Mixture-of-Experts
  pretraining task: Causal language modeling, knowledge distillation, multi-token prediction
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (RLVR and RLHF), multi-teacher on-policy distillation
  training corpus: 1 trillion tokens of distillation on top of Nemotron 3 Super and Nano, plus Indic and software-engineering data
  optimizer: AdamW
  number of parameters: 120B total, 12B activated (Super); 30B total, 3B activated (Lightning)
  maximum number of parameters (in million): 120000
  application: Agents, software engineering, long-context reasoning, image and video understanding
  has source code: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16, https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
  license: OpenMDW License 1.1
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

----------------------------------------
#### EleutherAI

- [GPT-Neo](https://orkg.org/paper/R370909)

  ```yaml
  Title: GPT-Neo: Large Scale Autoregressive Language Modeling with Mesh-Tensorflow
  model family: GPT
  date created: 2021-03-01
  organization: EleutherAI
  innovation: GPT-Neo by EleutherAI is an open-source alternative to proprietary models like GPT-3. Trained on the diverse "The Pile" dataset, its significance lies in democratizing access to large language models, fostering community-driven development, and promoting ethical considerations in AI research.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Pile - 840 GB open source text dataset that combines 22 pre existing datasets
  number of parameters: 125M, 350M, 1.3B, and 2.7B
  maximum number of parameters (in million): 2700
  extension: Similar to GPT-2 but uses local attention in every other layer with a window size of 256 tokens
  application: Text generation, but adaptable to many other NLP tasks when fine tuned.
  has source code: https://github.com/EleutherAI/gpt-neo, https://huggingface.co/docs/transformers/model_doc/gpt_neo
  blog post: https://huggingface.co/blog/few-shot-learning-gpt-neo-and-inference-api, https://www.section.io/engineering-education/leveraging-gptneo-to-generate-ai-based-blog-content/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GPT-J](https://orkg.org/paper/R595049)

  ```yaml
  Title: GPT-J-6B: A 6 billion parameter autoregressive language model
  model family: GPT
  date created: 2021-05-01
  organization: EleutherAI
  innovation: GPT-J-6B by EleutherAI stands out for its open-source accessibility, training on the diverse "Pile" dataset, and its development by an independent research organization. The model emphasizes democratization in AI, showcasing that state-of-the-art advancements aren't limited to large corporations. EleutherAI's transparent approach and emphasis on open research further distinguish GPT-J in the LLM landscape.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Pile corpus, a large-scale curated dataset created by EleutherAI
  tokenization: same set of Byte Pair Encoding (BPE) Tokenizer as GPT-2/GPT-3
  number of parameters: 6B
  maximum number of parameters (in million): 6000
  hardware used: TPU v3-256 pod
  extension: GPT-J 6B is a Transformer model trained using Mesh Transformer JAX and same tokenizer as GPT2/3
  application: generating text from a prompt, but is advised to be finetuned for more effective performance
  has source code: https://huggingface.co/EleutherAI/gpt-j-6b, https://github.com/kingoflolz/mesh-transformer-jax
  blog post: https://en.wikipedia.org/wiki/GPT-J
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GPT-NeoX-20B](https://orkg.org/paper/R320520/R370962)

  ```yaml
  Title: GPT-NeoX-20B: An Open-Source Autoregressive Language Model
  model family: GPT
  date created: 2022-04-01
  organization: EleutherAI
  innovation: GPT-NeoX-20B is a 20 billion parameter autoregressive language model with notable architectural differences from GPT-3, including the use of rotary positional embeddings. It excels in few-shot reasoning and is distinctively open-sourced, making it a significant contribution to the public research community. The model was trained on the Pile dataset.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Pile — 840 GB open source text dataset that combines 22 preexisting datasets
  optimizer: ZeRO, AdamW
  tokenization: train a new BPE tokenizer based on the Pile
  number of parameters: 20B
  maximum number of parameters (in million): 20000
  hardware used: AMD EPYC 7532 CPU, A100-SXM4-40GB GPU
  hardware information: trained GPT-NeoX-20B on twelve Supermicro AS-4124GO-NART servers, each with eight NVIDIA A100-SXM4-40GB GPUs and configured with two AMD EPYC 7532 CPUs
  extension: Similar to GPT-3 with rotary encoders instead of positional, parallel attention and feed forward layers, different initialization, and all dense layers instead of alternate dense/sparse
  application: range of language-understanding, mathematics and knowledge-based tasks
  has source code: https://github.com/EleutherAI/gpt-neox, other gpt-neo models, https://huggingface.co/EleutherAI/gpt-neox-20b
  blog post: https://blog.eleuther.ai/announcing-20b/
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Pythia](https://orkg.org/paper/R595113)

  ```yaml
  Title: Pythia: A suite for analyzing large language models across training and scaling
  model family: Pythia
  date created: 2023-03-13
  organization: EleutherAI
  innovation: The paper introduces Pythia, a suite of 16 Large Language Models (LLMs) trained on consistent public data, spanning from 70M to 12B parameters. Pythia provides public access to 154 checkpoints for each model, facilitating research into LLM training dynamics, memorization, and bias reduction. This unique setup offers novel insights into LLM behavior and evolution.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Two version of each of the eight models are released: one trained on the original Pile corpus and another trained on the deduplicated Pile corpus., Pile
  optimizer: ZeRO, Adam
  tokenization: BPE tokenizer that is trained specifically on the Pile same as used for GPT-NeoX-20B
  number of parameters: 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B
  maximum number of parameters (in million): 12000
  hardware used: A100-40GB GPU
  hardware information: training the 70M, 160M, and 410M models required 32 A100 GPUs with 40GB RAM, 1.0B, 1.4B, and 2.8B models used 64 A100-40GB GPUs. 6.9B model used 128 GPUs. And 12B model used 256 GPUs.
  extension: Trained with the library GPT-NeoX
  application: Research on language model’s behavior, functionality, and limitations
  has source code: pythia-deduped, pythia, https://github.com/EleutherAI/pythia
  blog post: https://www.eleuther.ai/papers-blog/pythia-a-suite-for-analyzing-large-language-modelsacross-training-and-scaling
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Llemma](https://arxiv.org/abs/2310.10631)

  ```yaml
  Title: Llemma: An Open Language Model For Mathematics
  model family: Llama
  date created: 2023-10-16
  organization: EleutherAI
  innovation: An open base model for mathematics that beats Minerva at equal size and can use tools and prove formal theorems without further fine-tuning.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (continued pre-training of Code Llama)
  training corpus: Proof-Pile-2 (scientific papers, mathematical web pages and code); 50B tokens for the 34B model
  number of parameters: 7B, 34B
  maximum number of parameters (in million): 34000
  hardware used: NVIDIA A100 40GB GPUs
  hardware information: Trained across 256 GPUs with the GPT-NeoX library.
  application: Mathematical reasoning, formal theorem proving
  has source code: https://github.com/EleutherAI/math-lm, https://huggingface.co/EleutherAI/llemma_34b
  license: Llama 2 Community License Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Facebook, Google, and UC Berkeley

- [Decision Transformers](https://orkg.org/paper/R370914/R370915)

  ```yaml
  Title: Decision Transformer: Reinforcement Learning via Sequence Modeling
  model family: GPT, Control Transformers” (not per se a family, but grouping here those transformers that try to model more general control, RL-like, tasks)
  date created: 2021-06-01
  organization: Facebook, Google, UC Berkeley
  innovation: The Decision Transformer reframes Reinforcement Learning (RL) as a sequence modeling task, leveraging the Transformer architecture used in Large Language Models like GPT. It autoregressively models trajectories by conditioning on desired returns, past states, and actions, enabling it to generate optimal future actions. This approach offers a simplified and scalable solution to RL, especially in sparse reward settings.
  pretraining architecture: Decoder
  pretraining task: Next action prediction
  training corpus: Different corpus for different experiments
  optimizer: AdamW
  number of parameters: Same as GPT
  extension: Decision transformers use a GPT architecture and extend it by encoding trajectories in a way that they can be learned by an auto-regressive task
  application: General RL (reinforcement learning tasks)
  has source code: https://github.com/kzl/decision-transformer, https://huggingface.co/docs/transformers/main/en/model_doc/decision_transformer
  blog post: https://sites.google.com/berkeley.edu/decision-transformer
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### UC Berkeley

- [Trajectory Transformers](https://orkg.org/paper/R370916)

  ```yaml
  Title: Offline Reinforcement Learning as One Big Sequence Modeling Problem
  model family: GPT, Control Transformers” (not per se a family, but grouping here those transformers that try to model more general control, RL-like, tasks)
  date created: 2021-06-01
  organization: UC Berkeley
  innovation: The paper presents a novel approach to reinforcement learning (RL) by treating it as a sequence modeling problem. Using the Transformer architecture, traditionally employed in natural language processing, they model trajectories in RL tasks. This perspective simplifies design decisions and proves versatile across various RL challenges, including long-horizon tasks.
  pretraining architecture: Decoder
  pretraining task: predict most likely sequence
  training corpus: D4RL dataset and other RL datasets depending on the task at hand
  optimizer: Adam optimizer
  number of parameters: Smaller architecture than GPT
  extension: Similarly to the Decision transformers, the main extension introduced by Trajectory Transformers is a way to encode a trajectory (state, actions, rewards)
  application: General RL (reinforcement learning tasks)
  has source code: https://trajectory-transformer.github.io/, https://github.com/JannerM/trajectory-transformer
  blog post: https://bair.berkeley.edu/blog/2021/11/19/trajectory-transformer/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### AI21

- [Jurassic-1](https://orkg.org/paper/R370924)

  ```yaml
  Title: Jurassic-1: Technical details and evaluation
  model family: GPT
  date created: 2021-09-01
  organization: AI21
  innovation: The Jurassic-1 model's primary innovation in the context of Large Language Models is its enhanced tokenization efficiency, achieved through a larger 256K vocabulary SentencePiece tokenizer. This tokenizer captures a mix of word pieces, whole words, and multi-word expressions, allowing Jurassic-1 to represent text with 28% fewer tokens than GPT-3, leading to faster processing and broader domain prediction capabilities.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 300B tokens (same as GPT-3)
  tokenization: self-trained sentencepiece
  number of parameters: 178B (Jumbo), 17B (Grande), 7.5B (Large)
  maximum number of parameters (in million): 178000
  hardware used: graphics processing unit
  extension: Very similar to GPT-3, but far more parameters and improved training efficiency mostly because of the improved tokenizer. Also, different ratio of depth to breadth
  application: Similar to GPT-3
  has source code: https://github.com/ai21labs/lm-evaluation
  blog post: https://www.ai21.com/blog/ai21-studio-use-cases, https://www.ai21.com/blog/announcing-ai21-studio-and-jurassic-1
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Jamba](https://arxiv.org/abs/2403.19887)

  ```yaml
  Title: Jamba: A Hybrid Transformer-Mamba Language Model
  model family: Jamba
  date created: 2024-03-28
  organization: AI21
  innovation: Hybrid architecture that interleaves Transformer and Mamba (state-space) layers and adds Mixture-of-Experts to some layers, giving high throughput and a small memory footprint; fits on a single 80GB GPU and supports contexts up to 256K tokens.
  pretraining architecture: Hybrid Transformer-Mamba decoder with Mixture-of-Experts
  pretraining task: Causal language modeling
  tokenization: BPE, 64K vocabulary, each digit a separate token
  number of parameters: 52B total, 12B active
  maximum number of parameters (in million): 52000
  hardware used: NVIDIA H100 GPUs
  application: Long-context text generation
  has source code: https://huggingface.co/ai21labs/Jamba-v0.1
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Jamba-1.5](https://arxiv.org/abs/2408.12570)

  ```yaml
  Title: Jamba-1.5: Hybrid Transformer-Mamba Models at Scale
  model family: Jamba
  date created: 2024-08-22
  organization: AI21
  innovation: Scales the hybrid Transformer-Mamba Mixture-of-Experts architecture, with an effective 256K-token context; the new ExpertsInt8 quantization fits Jamba-1.5-Large on one machine with 8 80GB GPUs.
  pretraining architecture: Hybrid Transformer-Mamba decoder with Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning
  number of parameters: Jamba-1.5-Large: 398B total, 94B active; Jamba-1.5-Mini: 12B active
  maximum number of parameters (in million): 398000
  extension: Jamba-1.5-Mini, Jamba-1.5-Large
  application: Long-context chat and enterprise tasks
  has source code: https://huggingface.co/ai21labs/AI21-Jamba-1.5-Large
  license: Jamba Open Model License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Jamba2](https://huggingface.co/ai21labs/AI21-Jamba2-Mini)

  ```yaml
  Title: Jamba2 (model card and blog post)
  model family: Jamba
  date created: 2026-01-08
  organization: AI21
  innovation: A memory-efficient hybrid model for enterprise work that favours grounded answers and instruction following over long reasoning, built from the Jamba 1.5 pre-trained weights.
  pretraining architecture: Hybrid decoder (Mamba and attention); Mixture-of-Experts in the Mini version
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, on-policy Reinforcement learning
  training corpus: 500B curated tokens of mid-training on top of Jamba 1.5
  number of parameters: 3B, 52B (12B activated)
  maximum number of parameters (in million): 52000
  extension: Jamba2 3B, Jamba2 Mini
  application: Enterprise question answering, long documents, agents
  has source code: https://huggingface.co/ai21labs/AI21-Jamba2-Mini, https://huggingface.co/ai21labs/AI21-Jamba2-3B
  blog post: https://www.ai21.com/blog/introducing-jamba2/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

----------------------------------------
#### Anthropic

- [Anthropic Assistant](https://orkg.org/paper/R370926)

  ```yaml
  Title: A General Language Assistant as a Laboratory for Alignment
  model family: Transformer
  date created: 2021-12-01
  organization: Anthropic
  innovation: The paper introduces techniques to improve the alignment of Large Language Models (LLMs) with human values, specifically HHH--helpful, honest, and harmless. It delves into methods like context distillation and preference modeling over imitation learning. The goal is to ensure LLMs provide responses that are both relevant and in line with human expectations.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 400B tokens from filtered Common Crawl and Books. They also create several Dialogue Preference datasets for the RLHF training.
  number of parameters: 13M, 42M, 197M, 810M, 2.7B, 13B, and 52B
  maximum number of parameters (in million): 52000
  extension: These models do not introduce novelties at the architecture/pretraining level and they are based on GPT-3 but rather focuses on how to improve alignment through fine-tuning and prompting. Note that the Anthropic Assistant includes several models optimized for different tasks. Latest versions of this work focus on the benefits of RLHF.
  application: Different models with different applications from general dialog to code assistant.
  license: N/A
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Claude 3](https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf)

  ```yaml
  Title: The Claude 3 Model Family: Opus, Sonnet, Haiku
  model family: Claude
  date created: 2024-03-04
  organization: Anthropic
  innovation: Anthropic's first Claude family with vision, offered in three sizes that trade capability against speed and cost, and aligned with a written constitution.
  pretraining task: Text generation from text and images
  fine-tuning task: Reinforcement learning from human feedback, Constitutional AI
  training corpus: Public web data up to August 2023, licensed third-party data, contractor data and internally generated data
  hardware used: Hardware from Amazon Web Services and Google Cloud
  extension: Claude 3 Opus, Claude 3 Sonnet, Claude 3 Haiku
  application: Chat, analysis, coding, vision, tool use
  blog post: https://www.anthropic.com/news/claude-3-family
  license: Closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### EleutherAI, Stability.ai, and LMU Munich

- [StableDiffusion](https://orkg.org/paper/R370936)

  ```yaml
  Title: High-Resolution Image Synthesis with Latent Diffusion Models
  model family: Diffusion
  date created: 2021-12-01
  organization: EleutherAI, Stability.ai, LMU Munich
  pretraining architecture: Encoder/Decoder
  pretraining task: Caption prediction
  training corpus: LAION-5B, a publicly available dataset derived from Common Crawl
  number of parameters: 890M (although there are different, smaller, variants)
  maximum number of parameters (in million): 890
  extension: Stable diffusion is basically the Latent Diffusion model developed by LMU Munich researchers + some learnings on conditional diffusion from DALL-e and Imagen
  application: Text to image
  has source code: https://github.com/CompVis/latent-diffusion, https://huggingface.co/CompVis/stable-diffusion, https://huggingface.co/spaces/stabilityai/stable-diffusion, https://github.com/Stability-AI/stablediffusion
  blog post: https://stability.ai/blog/stable-diffusion-public-release
  license: open, CreativeML Open RAIL++-M License
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Amazon

- [DQ-BART](https://orkg.org/paper/R370947)

  ```yaml
  Title: DQ-BART: Efficient Sequence-to-Sequence Model via Joint Distillation and Quantization
  model family: BART
  date created: 2022-03-01
  organization: Amazon
  innovation: The paper introduces DQ-BART, which innovatively combines model distillation and quantization to compress sequence-to-sequence models. It uniquely initializes student models by copying specific layers from the teacher and distills both the encoder and decoder. This approach achieves significant model compression with minimal performance loss.
  pretraining architecture: Encoder/Decoder
  pretraining task: denoising autoencoder
  training corpus: CNN/DM, XSUM, ELI5, WMT16 En-Ro (~1M tokens)
  number of parameters: Up to 30x reduction in parameters compared to standard BART
  hardware used: A100 GPU
  extension: Adds quantization and distillation to a BART model to improve performance and model size
  application: Text generation and understanding
  has source code: https://github.com/amazon-science/dq-bart
  blog post: https://www.amazon.science/publications/dq-bart-efficient-sequence-to-sequence-model-via-joint-distillation-and-quantization
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [AlexaTM 20B](https://orkg.org/paper/R594025)

  ```yaml
  Title: Alexatm 20b: Few-shot learning using a large-scale multilingual seq2seq model
  model family: transformer
  date created: 2022-08-01
  organization: Amazon
  innovation: The paper introduces AlexaTM 20B, the largest multilingual seq2seq model, trained on denoising and Causal Language Modeling tasks. This model excels at in-context learning with long contexts and showcases efficiency by outperforming much larger models like GPT3 175B in certain benchmarks. Additionally, it emphasizes a new paradigm for one-shot machine translation, especially for low-resource languages.
  pretraining architecture: Encoder/Decoder
  pretraining task: Optimizes denoising (80%) and Prefix LM (20%)
  training corpus: Wikipedia and mC4 datasets in 12 languages.
  optimizer: Adam optimizer
  number of parameters: 20B
  maximum number of parameters (in million): 20000
  hardware used: NVIDIA A100 GPU
  hardware information: trained AlexaTM 20B for 120 days on 128 A100 GPUs for the total of 500k updates with the accumulated batch size of 2 million tokens (total of 1 trillion token updates)
  extension: Derived from BART and layernorms located exactly at the beginning of each layer. Encoder initialized with internal 10B pre-trained encoder.
  application: Summarization, multi-lingual machine translation and NLU tasks
  has source code: https://github.com/amazon-science/alexa-teacher-models
  blog post: https://www.amazon.science/blog/20b-parameter-alexa-model-sets-new-marks-in-few-shot-learning
  license: Limited, non-commercial
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Amazon Nova](https://arxiv.org/abs/2506.12103)

  ```yaml
  Title: The Amazon Nova Family of Models: Technical Report and Model Card
  model family: Nova
  date created: 2024-12-03
  organization: Amazon
  innovation: Amazon's own family of foundation models, from a fast text-only model to multimodal versions that read text, images, documents and video, plus image and video generators.
  pretraining architecture: Transformer (Pro, Lite and Micro)
  pretraining task: Text generation from text, images, documents and video
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Proximal Policy Optimization
  hardware used: AWS Trainium1 chips, NVIDIA A100 and H100 GPUs
  extension: Nova Micro, Nova Lite, Nova Pro, Nova Premier, Nova Canvas, Nova Reel
  application: Enterprise assistants, agents, document and video understanding
  blog post: https://aws.amazon.com/blogs/aws/introducing-amazon-nova-frontier-intelligence-and-industry-leading-price-performance/
  license: Closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Tsinghua University

- [GLM](https://orkg.org/paper/R595041)

  ```yaml
  Title: GLM: General language model pretraining with autoregressive blank infilling
  model family: GLM (General Language Model)
  date created: 2022-03-01
  organization: Tsinghua University
  innovation: GLM's main innovation lies in its use of gap sentences for pretraining, along with a blank infilling objective during fine-tuning. This approach enhances the model's ability to generate coherent and contextually relevant text. By combining autoregressive decoding and text infilling, GLM achieves competitive performance on a variety of NLU tasks.
  pretraining architecture: Encoder/Decoder
  pretraining task: Auto regressive blank infilling
  training corpus: Pile, GLM-130B Chinese corpora, P3, DeepStruct finetuning dataset
  optimizer: Adam optimizer
  tokenization: uncased wordpiece
  number of parameters: Base = 110M, Large = 335M, and also 2B, 10B, 130B
  maximum number of parameters (in million): 130000
  hardware used: Nvidia V100 GPU
  hardware information: The models are trained on 64 V100 GPUs for 200K steps with batch size of 1024 and maximum sequence length of 512, which takes about 2.5 days for GLMLarge.
  extension: GLM has a bidirectional encoder and a unidirectional decoder in a unified model
  application: a General Language Model pretrained with an autoregressive blank-filling objective and can be finetuned on various natural language understanding and generation tasks.
  has source code: https://github.com/THUDM/GLM-130B
  blog post: http://keg.cs.tsinghua.edu.cn/glm-130b/posts/glm-130b/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### BigScience

- [T0](https://orkg.org/paper/R595140)

  ```yaml
  Title: Multitask prompted training enables zero-shot task generalization
  model family: T5
  date created: 2022-03-01
  organization: BigScience
  innovation: The paper introduces a model named T0, based on the T5 architecture, which is trained using a unique method of mapping natural language tasks into prompted forms. This approach, combined with training on multiple prompts and datasets, enables T0 to achieve robust generalization to unseen tasks, often surpassing larger models like GPT-3 in performance. The innovation lies in the effective use of prompts and multitask training to enhance zero-shot learning capabilities.
  pretraining architecture: Encoder/Decoder
  pretraining task: Masked Language Modeling
  fine-tuning task: Natural language prompts
  training corpus: T0 (Multiple-choice QA, Extractive QA, Closed-Book QA, Structure-To-Text, Sentiment, Summarization, Topic Classification, Paraphrase Identification. T0p (same as T0, with additional datasets from GPT-3’s evaluation suite). T0pp (same as T0p, with additional datasets from SuperGLUE, excluding NLI sets)
  number of parameters: T0-3B: 3 billion, T0, T0p, T0pp: 11 billion
  maximum number of parameters (in million): 11000
  hardware used: TPUv3
  hardware information: training runs corresponded to about 270 total hours of training on a v3-512 Cloud TPU device. Further, T5 was trained in Google’s Taiwan datacenter, whereas we trained in the europe-west4-a Cloud region. The gCO2eq/kWh published by Google for these datacenters are 540 and 410 respectively
  extension: T0 stands for "T5 for Zero Shot", obtained by fine-tuning the T5 model on multitask mixture covering many different NLP tasks. Compared with T0, T0p and T0pp were fine-tuned with more datasets. T0pp is recommended as it leads (on average) to the best performances on a variety of NLP tasks.
  application: Perform zero-shot inference tasks by specifying the query in natural language, and the models will generate a prediction.
  has source code: https://huggingface.co/bigscience/T0
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Huggingface, and Big Science

- [BLOOM](https://orkg.org/paper/R370980/R370989)

  ```yaml
  Title: BLOOM: A 176B-Parameter Open-Access Multilingual Language Model
  model family: GPT
  date created: 2022-07-01
  organization: Huggingface, Big Science
  innovation: BLOOM is an open-access Large Language Model (LLM) collaboratively designed by hundreds of researchers. Trained on the ROOTS corpus with 59 languages, it achieves competitive performance, especially after multitask prompted finetuning. The model and code are publicly released under the Responsible AI License.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: https://openreview.net/forum?id=UoEw6KigkUn, 366B tokens (1.5 TB of text data) multilingual dataset (46 natural languages and 13 programming languages)
  optimizer: Adam optimizer
  number of parameters: 560m, 1.1B, 1.7B, 3B, 7.1B, and 176B
  maximum number of parameters (in million): 176000
  hardware used: A100-80GB GPU
  hardware information: Training was conducted on 48 nodes, each having 8 NVIDIA A100 80GB GPUs (a total of 384 GPUs); due to possible hardware failures during training, we also maintained a reserve of 4 spare nodes. The nodes were equipped with 2x AMD EPYC 7543 32-Core CPUs and 512 GB of RAM, while the storage was handled by mix of full flash and hard disk drives using a SpectrumScale (GPFS) parallel file system shared between all nodes and users of the supercomputer. 4 NVLink GPU-to-GPU interconnects per node enabled intra-node communications while 4 Omni-Path 100 Gbps links per node, arranged in an enhanced hypercube 8D global topology, were used for inter-node communications.
  extension: Main difference to GPT-3 is that it uses full attention instead of sparse attention
  application: Same as GPT-3
  has source code: https://huggingface.co/docs/transformers/model_doc/bloom
  blog post: https://huggingface.co/blog/bloom-megatron-deepspeed, https://huggingface.co/blog/bloom-inference-pytorch-scripts, https://huggingface.co/blog/bloom-inference-optimization
  license: Open, but need to follow restrictions in Attachment A, BigScience RAIL License v1.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Meta AI

- [Galactica](https://orkg.org/paper/R595034)

  ```yaml
  Title: Galactica: A large language model for science
  model family: transformer
  date created: 2022-11-01
  organization: Meta AI
  innovation: Galactica is designed to revolutionize the way we access scientific knowledge, moving beyond the traditional store-and-retrieve approach. It efficiently absorbs technical knowledge, including complex LaTeX equations and chemical reactions, and demonstrates superior context-associative capabilities over traditional search engines. This model's architecture and approach highlight its potential to serve as a new, more efficient interface for scientific inquiry.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Trained on 106 billion tokens of open-access scientific text and data. This includes papers, textbooks, scientific websites, encyclopedias, reference material, knowledge bases, and more
  optimizer: AdamW
  tokenization: byte pair encoding
  number of parameters: mini: 125M, base: 1.3B, standard: 6.7B, large: 30B, huge: 120B
  maximum number of parameters (in million): 120000
  hardware used: A100-80GB GPU
  hardware information: We use the metaseq library for training the models, built by the NextSys team at Meta AI. For training the largest 120B model, we use 128 NVIDIA A100 80GB nodes. For inference Galactica 120B requires a single A100 node.
  extension: Transformer based architecture in a decoder-only setup with a few modifications. Data extensions include special tokens for working memory, citations, genetic data, and a few other biology related tasks.
  application: The models are designed to perform scientific tasks, including but not limited to citation prediction, scientific QA, mathematical reasoning, summarization, document generation, molecular property prediction and entity extraction.
  blog post: https://galactica.org/
  license: Limited, non-commerical CC BY-NC 4.0 license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [LLaMA](https://orkg.org/paper/R372832/R372839)

  ```yaml
  Title: LLaMA: Open and Efficient Foundation Language Models
  model family: LLaMa
  date created: 2023-02-27
  organization: Meta AI
  innovation: The LLaMA models prioritize efficiency, with LLaMA-13B outperforming larger models like GPT-3 using fewer parameters. They exclusively train on publicly available data, emphasizing both inference efficiency and democratizing access to powerful language models.
  pretraining architecture: Decoder
  pretraining task: Language Modeling
  fine-tuning task: instructions
  training corpus: Stack Exchange, ArXiv, Gutenberg and Books3, Wikipedia, Github, C4, CommonCrawl, approximately 1.4T tokens from various sources: 3.3 TB CommonCrawl (67%), 783GB C4 (15%), 328BG Github (4.5%), 83GB Wikipedia (4.5%), 85GB Books (4.5%), 92GB ArXiv (2.5%), and 78GB StackExchange (2.0%)
  optimizer: AdamW
  tokenization: the bytepair encoding (BPE) algorithm, using the implementation from Sentence-Piece. Notably, we split all numbers into individual digits, and fallback to bytes to decompose unknown UTF-8 characters.
  number of parameters: 6.7B, 13.0B, 32.5B, and 65.2B
  maximum number of parameters (in million): 65200
  hardware used: A100-80GB GPU
  hardware information: When training a 65B-parameter model, our code processes around 380 tokens/sec/GPU on 2048 A100 GPU with 80GB of RAM. This means that training over our dataset containing 1.4T tokens takes approximately 21 days.
  extension: LLaMA uses a Transformer architecture, and with extensions: Pre-normalization, SwiGLU activations, RoPE embeddings, reduced memory usage and runtime through efficient implementation of the causal multi-head attention, checkpointing to reduce the amount of activations that are recomputed during the backward pass, model and sequence parallelism to reduce memory usage of the model, and uses 1.4T BPE tokens after tokenization.
  application: Zero and few shot Commonsense reasoning, Question answering, mathematical reasoning, Code generation, Reading comprehension, and multitask understanding.
  has source code: https://huggingface.co/docs/transformers/main/model_doc/llama, https://github.com/facebookresearch/llama
  blog post: https://ai.facebook.com/blog/large-language-model-llama-meta-ai/
  license: Limited, Non-commercial bespoke license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Llama 2](https://orkg.org/paper/R602332)

  ```yaml
  Title: Llama 2: Open Foundation and Fine-Tuned Chat Models
  model family: LLaMa
  date created: 2023-07-18
  organization: Meta AI
  innovation: The paper introduces Llama 2-Chat, a fine-tuned Large Language Model optimized for dialogue use cases, ranging from 7 billion to 70 billion parameters. It outperforms most open-source chat models and emphasizes safety through specific data annotation and tuning. , The primary architectural differences from Llama 1 include increased context length and grouped-query attention (GQA).
  pretraining architecture: Decoder
  pretraining task: Self-supervized Learning
  fine-tuning task: both instruction tuning and reinforcement learning from human feedback for Llama-2-Chat
  training corpus: No specific information available other than "A new mix of publicly available online data
  optimizer: AdamW
  tokenization: sentencepiece
  number of parameters: 7B, 13B, 34B, 70B
  maximum number of parameters (in million): 70000
  hardware used: A100-80GB GPU
  hardware information: models were pretrained on Meta’s Research Super Cluster (RSC) as well as internal production clusters, both of which use NVIDIA A100s.
  extension: Llama-2-Chat
  application: Research on LLMs demonstrating multitask abilities such as reading comprehension, commonsense reasoning, math and coding abilities
  has source code: https://github.com/facebookresearch/llama
  blog post: https://ai.meta.com/blog/llama-2/, https://ai.meta.com/resources/models-and-libraries/llama/
  license: Llama 2 Community License Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Code Llama](https://arxiv.org/abs/2308.12950)

  ```yaml
  Title: Code Llama: Open Foundation Models for Code
  model family: LLaMa
  date created: 2023-08-24
  organization: Meta AI
  innovation: Code-specialised models initialised from Llama 2 and further trained on code, with infilling, support for long inputs (trained on 16K-token sequences) and zero-shot instruction following for programming tasks.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Infilling
  fine-tuning task: Instruction tuning (Code Llama - Instruct)
  training corpus: 500B tokens of a code-heavy dataset (1T tokens for the 70B model); Code Llama - Python is trained on a further 100B tokens of Python
  optimizer: AdamW
  tokenization: BPE, same tokenizer as Llama and Llama 2
  number of parameters: 7B, 13B, 34B, 70B
  maximum number of parameters (in million): 70000
  hardware used: NVIDIA A100-80GB GPUs
  hardware information: Training all 12 Code Llama models took 1400K GPU hours on A100-80GB hardware.
  extension: Code Llama - Python, Code Llama - Instruct
  application: Code generation, code completion and infilling
  has source code: https://huggingface.co/codellama/CodeLlama-70b-hf
  license: Llama 2 Community License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MobileLLM](https://arxiv.org/abs/2402.14905)

  ```yaml
  Title: MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases
  model family: MobileLLM
  date created: 2024-02-22
  organization: Meta AI
  innovation: Shows that for sub-billion models architecture matters more than commonly thought: a deep-and-thin design with embedding sharing, grouped-query attention and immediate block-wise weight sharing gives clear accuracy gains for on-device models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 1T tokens
  optimizer: Adam
  tokenization: Vocabulary of 32K
  number of parameters: 125M, 350M (later 600M, 1B, 1.5B)
  maximum number of parameters (in million): 1500
  hardware used: 32 NVIDIA A100 GPUs
  extension: MobileLLM-LS (layer sharing)
  application: On-device text generation, chat, API calling
  has source code: https://github.com/facebookresearch/MobileLLM, https://huggingface.co/facebook/MobileLLM-1B
  license: FAIR Noncommercial Research License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Chameleon](https://arxiv.org/abs/2405.09818)

  ```yaml
  Title: Chameleon: Mixed-Modal Early-Fusion Foundation Models
  model family: Chameleon
  date created: 2024-05-16
  organization: Meta AI
  innovation: An early-fusion, token-based model that turns images into discrete tokens and trains a single transformer from scratch on interleaved text and images, so it can both understand and generate any mix of the two.
  pretraining architecture: Decoder (early-fusion, mixed-modal)
  pretraining task: Causal language modeling over interleaved text and image tokens
  fine-tuning task: Supervised fine-tuning, safety alignment
  training corpus: About 10T tokens of interleaved mixed-modal data
  optimizer: AdamW
  tokenization: BPE text tokenizer plus a new discrete image tokenizer
  number of parameters: 7B, 34B
  maximum number of parameters (in million): 34000
  hardware used: NVIDIA A100 80GB GPUs
  application: Image captioning, visual question answering, text generation, interleaved image and text generation
  has source code: https://github.com/facebookresearch/chameleon, https://huggingface.co/facebook/chameleon-30b
  license: Chameleon Research License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Llama 3](https://arxiv.org/abs/2407.21783)

  ```yaml
  Title: The Llama 3 Herd of Models
  model family: LLaMa
  date created: 2024-07-31
  organization: Meta AI
  innovation: Herd of dense models up to 405B parameters with 128K context and native multilinguality, coding, reasoning and tool use; the 405B model is competitive with leading closed models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Rejection sampling, Direct Preference Optimization
  training corpus: About 15T multilingual tokens (15.6T for the 405B model)
  optimizer: AdamW
  tokenization: 128K-token vocabulary: 100K tiktoken tokens plus 28K additional tokens for non-English languages
  number of parameters: 8B, 70B, 405B
  maximum number of parameters (in million): 405000
  hardware used: Up to 16K NVIDIA H100 80GB GPUs
  hardware information: Trained on Meta's Grand Teton AI server platform, with each H100 running at 700W TDP with 80GB HBM3.
  extension: Llama 3.1 Instruct models, Llama Guard 3
  application: Multilingual chat, coding, reasoning, tool use
  has source code: https://github.com/meta-llama/llama-models, https://huggingface.co/meta-llama/Llama-3.1-405B
  blog post: https://ai.meta.com/blog/meta-llama-3-1/
  license: Llama 3.1 Community License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Llama 3.3](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)

  ```yaml
  Title: Llama 3.3 (model card)
  model family: Llama
  date created: 2024-12-06
  organization: Meta AI
  innovation: A 70B text-only model released only in instruction-tuned form, whose gains over Llama 3.1 70B come from better post-training on the same scale of pre-training data.
  pretraining architecture: Decoder with grouped-query attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning from human feedback
  training corpus: About 15 trillion tokens of public data; over 25M synthetic fine-tuning examples
  number of parameters: 70B
  maximum number of parameters (in million): 70000
  hardware used: NVIDIA H100-80GB GPUs
  application: Multilingual chat, coding, tool use
  has source code: https://github.com/meta-llama/llama-models, https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct
  license: Llama 3.3 Community License Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Llama 4](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)

  ```yaml
  Title: The Llama 4 herd (model card and blog post)
  model family: LLaMA
  date created: 2025-04-05
  organization: Meta AI
  innovation: Meta's first open-weight models built as a Mixture-of-Experts with native multimodality through early fusion; interleaved attention layers without positional embeddings let Scout accept inputs of up to 10M tokens.
  pretraining architecture: Decoder, Mixture-of-Experts with early fusion of text and image tokens
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Supervised fine-tuning, online Reinforcement learning, Direct Preference Optimization
  training corpus: About 40 trillion tokens (Scout) and 22 trillion tokens (Maverick) of multimodal data
  number of parameters: 109B (17B activated, Scout), 400B (17B activated, Maverick)
  maximum number of parameters (in million): 400000
  hardware used: NVIDIA H100 GPUs
  hardware information: Pre-training took 5.0M GPU hours (Scout) and 2.38M GPU hours (Maverick).
  extension: Llama 4 Scout, Llama 4 Maverick
  application: Multilingual chat, image reasoning, long documents, coding
  has source code: https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E, https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E
  blog post: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
  license: Llama 4 Community License
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Meta AI, University of Washington, and University of Hong Kong

- [InstructOR](https://orkg.org/paper/R595052)

  ```yaml
  Title: One Embedder, Any Task: Instruction-Finetuned Text Embeddings
  model family: T5
  date created: 2022-12-01
  organization: Meta AI, University of Washington, University of Hong Kong
  innovation: InstructOR is built on the GTR model architecture, initialized from T5 models, and fine-tuned on information search datasets. It uses a single encoder to encode input text and task instructions. The training objective distinguishes between good and bad candidate outputs based on their cosine similarity in embeddings.
  pretraining architecture: Encoder/Decoder
  fine-tuning task: Wide variety of instruction based text-to-text tasks
  training corpus: Finetuned on MEDI
  optimizer: AdamW
  number of parameters: 330M
  maximum number of parameters (in million): 330
  hardware used: A100-40GB GPU
  extension: Fine-tunes T5 explicitly to optimize encoder to produce a general purpose text string embedding useful for many NLU tasks.
  application: Any NLU task requiring a single text string embedding. As of April 2023 InstructOR is the top-ranked system on the Massive Text Embedding Benchmark (MTEB).
  has source code: https://huggingface.co/hkunlp/instructor-xl
  blog post: https://pub.towardsai.net/paper-review-instructor-one-embedder-any-task-6a846b0d3ba
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Stanford University

- [Alpaca](https://orkg.org/paper/R595000)

  ```yaml
  Title: Alpaca: A strong, replicable instruction-following model
  model family: LLaMa
  date created: 2023-03-01
  organization: Stanford University
  innovation: Alpaca 7B is fine-tuned from the LLaMA 7B model on 52K instruction-following demonstrations. On preliminary evaluation of single-turn instruction following, Alpaca behaves qualitatively similarly to OpenAI’s text-davinci-003, while being surprisingly small and easy/cheap to reproduce (<600$).
  pretraining architecture: Decoder
  fine-tuning task: supervized open-domain instruction finetuning
  training corpus: 52K instruction-following data generated from OpenAI’s text-davinci-003 using self-instruct mechanism, from 175 human-written instruction-output pairs was leveraged to finetune the model
  number of parameters: 7B, 13B, 33B, 65B
  maximum number of parameters (in million): 65000
  hardware used: A100-80GB GPU
  hardware information: fine-tuned the LLaMA models using Hugging Face’s training framework, taking advantage of techniques like Fully Sharded Data Parallel and mixed precision training. For our initial run, fine-tuning a 7B LLaMA model took 3 hours on 8 80GB A100s, which costs less than $100 on most cloud compute providers.
  extension: Alpaca is fine-tuned from a 7B LLaMA model
  application: Evaluated on a variety of text generation and classification tasks.
  has source code: https://github.com/tatsu-lab/stanford_alpaca
  blog post: https://medium.com/version-1/stanford-alpaca-a-small-yet-mighty-language-model-for-instruction-following-tasks-af9e92e87d9a
  license: Limited, non-commercial license CC-BY-NC-SA-4.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Large Model Systems Organization

- [Vicuna](https://orkg.org/paper/R602383)

  ```yaml
  Title: Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT Quality
  model family: LLaMa
  date created: 2023-03-30
  organization: Large Model Systems Organization
  innovation: Vicuna is an open-source chatbot trained by fine-tuning LLaMA on user-shared conversations collected from ShareGPT. Preliminary evaluation using GPT-4 as a judge shows Vicuna-13B achieves more than 90%* quality of OpenAI ChatGPT and Google Bard while outperforming other models like LLaMA and Stanford Alpaca in more than 90%* of cases.
  pretraining architecture: Decoder
  fine-tuning task: supervized open-domain instruction finetuning
  training corpus: Vicuna is finetuned with 70K user-shared ChatGPT conversations user-shared conversations collected from ShareGPT.com
  number of parameters: 7B, 13B, 33B
  maximum number of parameters (in million): 33000
  hardware used: A100-80GB GPU
  hardware information: The training is done with 8x A100 GPUs. The longest single training run takes around 2 days. They utilized SkyPilot managed spot instances for saving training costs and FlashAttention for memory optimizations.
  extension:  stable-vicuna-13b-delta, Vicuna v1.3 is fine-tuned from LLaMA with supervised instruction fine-tuning.
  application: chatbot
  has source code: https://chat.lmsys.org/, https://huggingface.co/lmsys/vicuna-33b-v1.3, https://huggingface.co/lmsys/vicuna-13b-v1.3, https://huggingface.co/lmsys/vicuna-7b-v1.3, https://github.com/lm-sys/FastChat
  blog post: https://lmsys.org/blog/2023-03-30-vicuna/
  license:  Non-commercial license
  research problem: transformer model, Large Language Models (LLMs)
  ```

----------------------------------------
#### Bloomberg, and Johns Hopkins University

- [BloombergGPT](https://arxiv.org/abs/2303.17564)

  ```yaml
  Title: BloombergGPT: A Large Language Model for Finance
  model family: BLOOM
  date created: 2023-03-30
  organization: Bloomberg, Johns Hopkins University
  innovation: The first large language model built for finance, trained on an even mix of Bloomberg's financial archive and public text so that it leads on financial tasks without losing general ability.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 363B tokens of financial data and 345B tokens of general text (569B tokens used in training)
  optimizer: AdamW
  tokenization: Unigram, vocabulary of 131,072
  number of parameters: 50B
  maximum number of parameters (in million): 50000
  hardware used: NVIDIA A100 40GB GPUs
  hardware information: 512 GPUs on 64 AWS p4d.24xlarge instances, with a total budget of 1.3M GPU hours.
  application: Financial sentiment analysis, entity recognition, question answering
  license: Closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### MosaicML

- [MPT-7B](https://orkg.org/paper/R602349)

  ```yaml
  Title: Introducing MPT-7B: A New Standard for Open-Source, Commercially Usable LLMs
  model family: MosaicPretrainedTransformer (MPT) models
  date created: 2023-05-05
  organization: MosaicML
  innovation: MosaicML tries to provide a commercially-usable, open-source model that matches (and - in many ways - surpasses) LLaMA-7B. It is trained on a large amount of data (1T tokens like LLaMA).
  pretraining architecture: Decoder
  pretraining task: Language Modeling
  fine-tuning task: Conversations for the Chat model, Short instructions for the Instruct model, Excerpts of fiction books for StoryWriter
  training corpus: Semantic Scholar ORC, The Stack Dedup, RedPajama, C4, mC4
  optimizer: LION
  tokenization: EleutherAI's gpt-neox-20b BPE tokenizer trained on the Pile corpus
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: A100-40GB GPU
  hardware information: A100-80GB GPU was used in model finetuning,  took ~9.5 days to train on 440xA100-40GB GPUs, and cost ~$200k
  extension: MPT-7B-StoryWriter-65k+, MPT-7B-Chat, MPT-7B-Instruct
  application: Multiple tasks similar to LLaMA such as reasoning or code generation
  has source code: https://huggingface.co/mosaicml/mpt-7b
  blog post: https://www.youtube.com/watch?v=KSlWkrByc0o&t=9s, https://www.mosaicml.com/blog/mpt-7b
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MPT-30B](https://orkg.org/paper/R602501)

  ```yaml
  Title: Introducing MPT-30B: Raising the bar for open-source foundation models
  model family: MosaicPretrainedTransformer (MPT) models
  date created: 2023-06-22
  organization: MosaicML
  pretraining architecture: Decoder
  pretraining task: Language Modeling
  fine-tuning task: Finetuning on longer context data using sample subsets of datasets only samples with at least 4096 tokens of instances in base model dataset for the 8K context window model, A large collection of chat datasets for the Chat model, Instructions following for the Instruct model
  training corpus: RedPajama - StackExchange, RedPajama - arXiv, RedPajama - Books, Semantic Scholar ORC, The Stack - Markdown, RedPajama - Wikipedia, The Stack - Selected Languages, RedPajama - CommonCrawl, c4 - English - SemDedup, mC4 3.1.0 - English
  optimizer: LION
  tokenization: EleutherAI's gpt-neox-20b BPE tokenizer trained on the Pile corpus
  number of parameters: 30B
  maximum number of parameters (in million): 30000
  hardware used: A100-40GB GPU, H100-80GB GPU
  hardware information: The model was trained in three stages using the MosaicML Platform: (i) First it was trained on 440 A100-40GBs with a batch size of 1760. (ii) Then, on 216 A100-40GBs with a batch size of 1728. (iii) Training was completed on 256 H100-80GBs with a batch size of 512 with 8k context length and 50B tokens. The model was trained with sharded data parallelism using FSDP and used the LION optimizer.
  extension: MPT-30B 8k Context Window, MPT-30B-Chat, MPT-30B-Instruct
  application: Multiple text generation tasks. This model demonstrates good coding ability better than its predecessor as well as specifically finetuned code writers.
  has source code: https://huggingface.co/mosaicml/mpt-30b
  blog post: https://www.mosaicml.com/blog/mpt-30b
  license: Apache 2.0
  research problem: transformer model, Large Language Models (LLMs)
  ```

----------------------------------------
#### BigCode Project

- [StarCoder](https://orkg.org/paper/R609229)

  ```yaml
  Title: StarCoder: may the source be with you!
  model family: SantaCoder
  date created: 2023-05-09
  organization: BigCode Project
  innovation: StarCoder introduces novel features like an 8K context length, Fill-in-the-Middle (FIM) infilling, and Multi-Query-Attention (MQA) for fast inference. It outperforms other open LLMs for code and matches the OpenAI code-cushman-001 model. Additionally, it emphasizes safe open model release with improved PII redaction and an integrated attribution tool.
  pretraining architecture: Decoder
  fine-tuning task: Python-specific variant
  training corpus: StarCoderBase was trained using the dataset "The Stack v1.2" (Kocetkov et al., 2022), which exclusively contains data from permissively licensed GitHub repositories. The training set was further refined by selecting 86 languages out of the 358 programming languages present in The Stack, based on criteria like data volume, popularity, and active support. The assignment of data to programming languages was done based on file extensions.
  optimizer: Adam optimizer
  tokenization: use the Hugging Face Tokenizers library (MOI et al., 2022) to train a byte-level Byte-Pair-Encoding with a vocabulary size of 49,152 tokens—including the sentinel tokens
  number of parameters: 15.5B
  maximum number of parameters (in million): 15500
  hardware used: A100-80GB GPU
  hardware information: trained our model on a GPU cluster with 512 A100 80 GB GPUs distributed across 64 nodes. We partitioned the model with a 3D-parallel layout that shards the model with both tensor and pipeline parallelism rank 4, requiring 16 GPUs (two nodes) for one replica.
  application: potential in generating code across multiple programming languages, and acting as a virtual technical assistant without the need for instruction-tuning or RLHF
  has source code: https://github.com/bigcode-project/starcoder
  blog post: https://huggingface.co/blog/starcoder
  license: OpenRAIL-M license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [StarCoder 2](https://arxiv.org/abs/2402.19173)

  ```yaml
  Title: StarCoder 2 and The Stack v2: The Next Generation
  model family: StarCoder
  date created: 2024-02-29
  organization: BigCode Project
  innovation: Code models trained on The Stack v2, built with Software Heritage and covering 619 programming languages plus pull requests, notebooks and documentation; StarCoder2-15B matches or outperforms CodeLlama-34B, a model more than twice its size, with full transparency about the training data.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Fill-in-the-middle
  training corpus: The Stack v2 (619 programming languages plus other high-quality sources), 3.3 to 4.3 trillion tokens
  number of parameters: 3B, 7B, 15B
  maximum number of parameters (in million): 15000
  application: Code completion, code generation, code reasoning
  has source code: https://huggingface.co/bigcode/starcoder2-15b
  license: BigCode OpenRAIL-M
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Technology Innovation Institute

- [Falcon](https://orkg.org/paper/R602339/R602340)

  ```yaml
  Title: Falcon-40B: an open large language model with state-of-the-art performance
  model family: transformer
  date created: 2023-05-25
  organization: Technology Innovation Institute
  innovation: Falcon-7B and Falcon-40B have been trained on 1.5 trillion and 1 trillion tokens respectively, in line with modern models optimising for inference. The key ingredient for the high quality of the Falcon models is their training data, predominantly based (>80%) on RefinedWeb — a novel massive web dataset based on CommonCrawl. Another interesting feature of the Falcon models is their use of multiquery attention.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Falcon RefinedWeb
  optimizer: AdamW
  number of parameters: 7B, 40B
  maximum number of parameters (in million): 40000
  hardware used: A100-40GB GPU
  hardware information: Falcon-40B-Instruct was trained on AWS SageMaker, on 64 A100 40GB GPUs in P4d instances. , Falcon-7B-Instruct was trained on AWS SageMaker, on 32 A100 40GB GPUs in P4d instances. , Falcon-40B was trained on 384 A100 40GB GPUs, using a 3D parallelism strategy (TP=8, PP=4, DP=12) combined with ZeRO., Falcon-7B was trained on 384 A100 40GB GPUs, using a 2D parallelism strategy (PP=2, DP=192) combined with ZeRO.
  extension: Falcon-Instruct
  application: Research on large language models; as a foundation for further specialization and finetuning for specific usecases (e.g., summarization, text generation, chatbot, etc.)
  has source code: https://huggingface.co/tiiuae/falcon-7b, https://huggingface.co/tiiuae/falcon-40b
  blog post: https://huggingface.co/blog/falcon
  license: Apache 2.0
  research problem: transformer model, Large Language Models (LLMs)
  ```

- [Falcon 180B](https://arxiv.org/abs/2311.16867)

  ```yaml
  Title: The Falcon Series of Open Language Models
  model family: Falcon
  date created: 2023-11-28
  organization: Technology Innovation Institute
  innovation: Documents the Falcon 7B, 40B and 180B family; Falcon-180B was trained on over 3.5 trillion tokens, the largest openly documented pretraining run at the time, and approaches PaLM-2-Large performance.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Over 3.5 trillion tokens, predominantly filtered and deduplicated web data (RefinedWeb) plus curated sources; a 600B-token extract of the web dataset is public
  optimizer: AdamW
  number of parameters: 7B, 40B, 180B
  maximum number of parameters (in million): 180000
  hardware used: Up to 4,096 NVIDIA A100 40GB GPUs
  hardware information: Trained on cost-efficient AWS cloud infrastructure with only 50 Gbps interconnect per accelerator.
  extension: Falcon-180B-Chat
  application: General text generation and chat
  has source code: https://huggingface.co/tiiuae/falcon-180B
  blog post: https://falconllm.tii.ae/falcon-180b.html
  license: Falcon-180B TII License (Falcon 7B and 40B: Apache 2.0)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Falcon Mamba](https://arxiv.org/abs/2410.05355)

  ```yaml
  Title: Falcon Mamba: The First Competitive Attention-free 7B Language Model
  model family: Falcon
  date created: 2024-10-07
  organization: Technology Innovation Institute
  innovation: A pure Mamba language model at 7B scale that, according to its authors, matches or beats Transformer models of similar size, while generating at constant memory and speed regardless of context length.
  pretraining architecture: Selective state space model (Mamba, attention-free)
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning (Falcon Mamba 7B Instruct)
  training corpus: 5.8 trillion tokens
  optimizer: AdamW
  tokenization: Falcon tokenizer
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: 256 NVIDIA H100 80GB GPUs
  extension: Falcon Mamba 7B Instruct
  application: Text generation, long-sequence inference
  has source code: https://huggingface.co/tiiuae/falcon-mamba-7b
  license: TII Falcon Mamba 7B License (based on Apache 2.0)
  research problem: Large Language Models (LLMs), state space model
  ```

- [Falcon-H1](https://arxiv.org/abs/2507.22448)

  ```yaml
  Title: Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance
  model family: Falcon
  date created: 2025-07-30
  organization: Technology Innovation Institute
  innovation: Parallel hybrid architecture that runs Transformer attention and Mamba-based state-space heads side by side, giving strong performance per parameter, contexts up to 256K tokens and support for 18 languages.
  pretraining architecture: Hybrid attention and state-space (Mamba) decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: Filtered web data (about 11T tokens retained from FineWeb), multilingual, code and mathematics data
  optimizer: AdamW
  number of parameters: 0.5B, 1.5B, 1.5B-deep, 3B, 7B, 34B
  maximum number of parameters (in million): 34000
  hardware used: 4,096 NVIDIA H100 GPUs
  extension: Falcon-H1 instruction-tuned and quantised models
  application: Multilingual chat, reasoning, long-context tasks
  has source code: https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct
  license: Falcon LLM License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Falcon-H1R](https://arxiv.org/abs/2601.02346)

  ```yaml
  Title: Falcon-H1R: Pushing the Reasoning Frontiers with a Hybrid Model for Efficient Test-Time Scaling
  model family: Falcon
  date created: 2026-01-05
  organization: Technology Innovation Institute
  innovation: A 7B hybrid model tuned for reasoning that matches larger models, and whose fast parallel architecture makes it cheap to sample many answers and select the most confident ones.
  pretraining architecture: Hybrid decoder with parallel attention and Mamba heads
  pretraining task: Causal language modeling (post-training of Falcon-H1-7B-Base)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  optimizer: AdamW
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: NVIDIA H100 GPUs
  application: Mathematics, coding, science
  has source code: https://huggingface.co/tiiuae/Falcon-H1R-7B
  license: Falcon LLM License
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

----------------------------------------
#### Berkeley AI Research

- [OpenLLaMA v1](https://orkg.org/paper/R603838/R603839)

  ```yaml
  Title: OpenLLaMA: An Open Reproduction of LLaMA
  model family: LLaMa
  date created: 2023-06-16
  organization: Berkeley AI Research
  innovation: The only difference between OpenLLaMA setting and the original LLaMA is the dataset used: OpenLLaMA employs open datasets rather than the one utilized by the original LLaMA.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: We train our models on the RedPajama dataset released by Together, which is a reproduction of the LLaMA training dataset containing over 1.2 trillion tokens., RedPajama
  optimizer: AdamW
  number of parameters: 3B, 7B, 13B
  maximum number of parameters (in million): 13000
  hardware used: cloud TPU-v4
  hardware information: The models are trained on cloud TPU-v4s using EasyLM, a JAX based training pipeline we developed for training and fine-tuning large language models. We employ a combination of normal data parallelism and fully sharded data parallelism (also know as ZeRO stage 3) to balance the training throughput and memory usage.
  extension: public preview of OpenLLaMA, a permissively licensed open source reproduction of Meta AI’s LLaMA.
  application: same as LLaMA
  has source code: https://github.com/openlm-research/open_llama, https://huggingface.co/openlm-research/open_llama_13b, https://huggingface.co/openlm-research/open_llama_7b, https://huggingface.co/openlm-research/open_llama_3b
  blog post: https://github.com/openlm-research/open_llama
  license: Apache 2.0
  research problem: transformer model, Large Language Models (LLMs)
  ```

- [OpenLLaMA v2](https://orkg.org/paper/R603838/R603840)

  ```yaml
  Title: OpenLLaMA: An Open Reproduction of LLaMA
  model family: LLaMa
  date created: 2023-07-16
  organization: Berkeley AI Research
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: The v2 models are trained on a mixture of the Falcon refined-web dataset, the StarCoder dataset and the wikipedia, arxiv, book and stackexchange part of the RedPajama dataset., Starcoder, Falcon refined-web
  optimizer: AdamW
  number of parameters: 3B, 7B
  maximum number of parameters (in million): 7000
  hardware used: cloud TPU-v4
  extension: public preview of OpenLLaMA, a permissively licensed open source reproduction of Meta AI’s LLaMA.
  application: same as LLaMA
  has source code: https://huggingface.co/openlm-research/open_llama_7b_v2, https://huggingface.co/openlm-research/open_llama_3b_v2
  blog post: https://github.com/openlm-research/open_llama
  license: Apache 2.0
  research problem: transformer model, Large Language Models (LLMs)
  ```

----------------------------------------
#### Cerebras, Mohamed bin Zayed University of Artificial Intelligence, and Inception

- [JAIS](https://orkg.org/paper/R609266)

  ```yaml
  Title: Jais and Jais-chat: Arabic-Centric Foundation and Instruction-Tuned Open Generative Large Language Models
  model family: GPT
  date created: 2023-08-30
  organization: Cerebras, Mohamed bin Zayed University of Artificial Intelligence, Inception
  innovation: The paper introduces Jais and Jais-chat, state-of-the-art Arabic-centric LLMs. These models are trained bilingually with Arabic and English, addressing the underrepresentation of Arabic in the LLM space. They combine specialized Arabic text processing with advanced model architectures, offering superior performance in Arabic while remaining competitive in English.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction Tuning
  training corpus: An English dataset comprising 232B tokens from Pile-CC, Books3, ArXiv, PubMed Central, OpenWebText2, Wikipedia (en), FreeLaw, PubMed Abstracts, DeepMind Math, Project Gutenberg, BookCorpus2, EuroParl, PhilPapers, Youtube Subtitles, NIH Grant Abstracts, Enron Emails. And 46B tokens from its Github subset., 3B tokens from English Wikipedia and 15B tokens from the Books3 corpus translated to Arabic., An Arabic dataset comprising 55B tokens from Abu El-Khair, Aranews, ArabicText 2022, ARabic subset of C4, Arabic Wikipedia, ArabicNews 202, Maktabah, UN Meeting transcripts, and other sources.
  optimizer: AdamW
  tokenization: Jais tokenizer
  number of parameters: 1.3B, 6.7B, and 13B
  maximum number of parameters (in million): 13000
  hardware used: Condor Galaxy 1 AI supercomputer
  hardware information: All training, hyper-parameter tuning, and instruction-tuning experiments were executed on the Condor Galaxy 1 (CG-1) AI supercomputer from Cerebras, built in partnership with G42. The final training and fine-tuning runs for Jais were performed on 16 CS-2 systems within CG-1. CG-1 is a Cerebras Wafer-Scale Cluster composed of Cerebras CS-2 systems, MemoryX, SwarmX, management, and input worker nodes.
  extension: Jais-chat
  application: various NLP tasks encompassing world knowledge and commonsense reasoning
  has source code: https://huggingface.co/inception-mbzuai/jais-13b
  blog post: https://inceptioniai.org/jais/
  license: Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Baichuan Inc.

- [Baichuan 2](https://arxiv.org/abs/2309.10305)

  ```yaml
  Title: Baichuan 2: Open Large-scale Language Models
  model family: Baichuan
  date created: 2023-09-19
  organization: Baichuan Inc.
  innovation: Multilingual 7B and 13B models trained from scratch on 2.6 trillion tokens, then the largest openly reported training run for models of this size, with strong results on Chinese benchmarks and vertical domains such as medicine and law.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: 2.6 trillion tokens
  optimizer: AdamW
  tokenization: BPE, vocabulary of 125,696
  number of parameters: 7B, 13B
  maximum number of parameters (in million): 13000
  extension: Baichuan 2-Chat
  application: Chinese and multilingual chat, medicine, law
  has source code: https://huggingface.co/baichuan-inc/Baichuan2-13B-Base
  license: Baichuan 2 Community License (commercial use requires a free licence)
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Alibaba Cloud

- [Qwen](https://arxiv.org/abs/2309.16609)

  ```yaml
  Title: Qwen Technical Report
  model family: Qwen
  date created: 2023-09-28
  organization: Alibaba Cloud
  innovation: Alibaba's first open Qwen series of base and chat models, with a large tiktoken-based vocabulary for efficient multilingual encoding, plus specialised Code-Qwen and Math-Qwen-Chat variants.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: Over 3 trillion tokens of web text, books, code and mathematics in Chinese, English and other languages
  optimizer: AdamW
  tokenization: BPE (tiktoken, starting from the cl100k_base vocabulary), about 152K tokens
  number of parameters: 1.8B, 7B, 14B
  maximum number of parameters (in million): 14000
  extension: Qwen-Chat, Code-Qwen, Code-Qwen-Chat, Math-Qwen-Chat
  application: Chat, coding, mathematics, tool use and agents
  has source code: https://github.com/QwenLM/Qwen, https://huggingface.co/Qwen/Qwen-14B
  license: Tongyi Qianwen License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen2](https://arxiv.org/abs/2407.10671)

  ```yaml
  Title: Qwen2 Technical Report
  model family: Qwen
  date created: 2024-07-15
  organization: Alibaba Cloud
  innovation: Dense models from 0.5B to 72B plus a 57B Mixture-of-Experts model with 14B active parameters, pretrained on over 7T tokens; the context window is extended with Dual Chunk Attention and YaRN.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: Over 7 trillion tokens covering a wide range of domains and languages
  tokenization: Byte-level BPE (Qwen tokenizer)
  number of parameters: 0.5B, 1.5B, 7B, 72B, and 57B-A14B (MoE)
  maximum number of parameters (in million): 72000
  extension: Qwen2-Instruct
  application: Multilingual chat, coding, mathematics, long-context tasks
  has source code: https://huggingface.co/Qwen/Qwen2-72B
  blog post: https://qwenlm.github.io/blog/qwen2/
  license: Apache 2.0 (72B: Tongyi Qianwen License)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen2.5-Coder](https://arxiv.org/abs/2409.12186)

  ```yaml
  Title: Qwen2.5-Coder Technical Report
  model family: Qwen
  date created: 2024-09-18
  organization: Alibaba Cloud
  innovation: Code models built on the Qwen2.5 architecture and continued on over 5.5 trillion tokens of code-specific data, with careful data cleaning, scalable synthetic data and balanced data mixing.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Fill-in-the-middle
  fine-tuning task: Instruction tuning
  training corpus: Over 5.5 trillion tokens from public code repositories and related sources
  tokenization: Inherited from Qwen2.5
  number of parameters: 0.5B, 1.5B, 3B, 7B, 14B, 32B
  maximum number of parameters (in million): 32000
  extension: Qwen2.5-Coder-Instruct
  application: Code generation, code completion, code reasoning
  has source code: https://huggingface.co/Qwen/Qwen2.5-Coder-32B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen2.5-Math](https://arxiv.org/abs/2409.12122)

  ```yaml
  Title: Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement
  model family: Qwen
  date created: 2024-09-18
  organization: Alibaba Cloud
  innovation: Improves itself at every stage: an earlier model writes the pre-training data, and a reward model guides fine-tuning, reinforcement learning and sampling at inference.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  training corpus: Qwen Math Corpus v2, over 1 trillion tokens
  number of parameters: 1.5B, 7B, 72B
  maximum number of parameters (in million): 72000
  extension: Qwen2.5-Math-Instruct, Qwen2.5-Math-RM
  application: Mathematical reasoning in English and Chinese, tool-integrated reasoning
  has source code: https://github.com/QwenLM/Qwen2.5-Math, https://huggingface.co/Qwen/Qwen2.5-Math-72B-Instruct
  license: Apache 2.0 (1.5B, 7B), Qwen License (72B)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen2.5](https://arxiv.org/abs/2412.15115)

  ```yaml
  Title: Qwen2.5 Technical Report
  model family: Qwen
  date created: 2024-12-19
  organization: Alibaba Cloud
  innovation: Scales pretraining data from 7T to 18T tokens and post-training to over 1 million supervised samples plus multi-stage reinforcement learning; the open Qwen2.5-72B-Instruct is competitive with Llama-3-405B-Instruct, a model about five times larger.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, offline reinforcement learning (DPO), online reinforcement learning (GRPO)
  training corpus: 18 trillion tokens
  tokenization: Byte-level BPE (Qwen tokenizer)
  number of parameters: 0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B
  maximum number of parameters (in million): 72000
  extension: Qwen2.5-Turbo and Qwen2.5-Plus (MoE, API), Qwen2.5-Math, Qwen2.5-Coder
  application: Chat, coding, mathematics, structured output
  has source code: https://github.com/QwenLM/Qwen2.5, https://huggingface.co/Qwen/Qwen2.5-72B
  blog post: https://qwenlm.github.io/blog/qwen2.5/
  license: Apache 2.0 (3B and 72B: Qwen License)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)

  ```yaml
  Title: Qwen2.5-VL Technical Report
  model family: Qwen
  date created: 2025-02-19
  organization: Alibaba Cloud
  innovation: A vision language model that locates objects with boxes or points, reads documents and charts, and follows videos lasting hours, using a dynamic-resolution vision transformer trained from scratch and absolute time encoding.
  pretraining architecture: Decoder with dynamic-resolution vision encoder
  pretraining task: Causal language modeling over text, image and video
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 4.1 trillion tokens
  tokenization: Vocabulary of 151,646
  number of parameters: 3B, 7B, 32B, 72B
  maximum number of parameters (in million): 72000
  application: Document parsing, visual grounding, video understanding, computer and phone agents
  has source code: https://github.com/QwenLM/Qwen3-VL, https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct
  blog post: https://qwenlm.github.io/blog/qwen2.5-vl/
  license: Qwen License (72B), Qwen Research License (3B), Apache 2.0 (7B and 32B)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215)

  ```yaml
  Title: Qwen2.5-Omni Technical Report
  model family: Qwen
  date created: 2025-03-26
  organization: Alibaba Cloud
  innovation: An end-to-end model that perceives text, images, audio and video and answers in both text and natural speech while streaming, using a Thinker-Talker design and time-aligned multimodal position embeddings (TMRoPE).
  pretraining architecture: Decoder (Thinker-Talker) with audio and vision encoders
  pretraining task: Causal language modeling over text, image, audio and video tokens
  fine-tuning task: Multimodal instruction tuning; Direct Preference Optimization for speech generation
  training corpus: Qwen2.5 text data plus 800B tokens of image and video, 300B tokens of audio and 100B tokens of video with audio
  tokenization: Qwen byte-level BPE tokenizer
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  application: Voice chat, audio and video understanding, speech generation
  has source code: https://github.com/QwenLM/Qwen2.5-Omni, https://huggingface.co/Qwen/Qwen2.5-Omni-7B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen3](https://arxiv.org/abs/2505.09388)

  ```yaml
  Title: Qwen3 Technical Report
  model family: Qwen
  date created: 2025-05-14
  organization: Alibaba Cloud
  innovation: Unifies a thinking mode for multi-step reasoning and a non-thinking mode for fast answers in one model, with a thinking budget to trade latency for quality; dense and MoE models trained on 36T tokens in 119 languages and dialects.
  pretraining architecture: Decoder (dense and Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Long chain-of-thought cold start, reasoning reinforcement learning, thinking-mode fusion, general reinforcement learning; strong-to-weak distillation for smaller models
  training corpus: About 36 trillion tokens covering 119 languages and dialects
  tokenization: Byte-level BPE (Qwen tokenizer)
  number of parameters: 0.6B, 1.7B, 4B, 8B, 14B, 32B (dense); 30B-A3B and 235B-A22B (MoE)
  maximum number of parameters (in million): 235000
  application: Reasoning, multilingual chat, coding, agents
  has source code: https://github.com/QwenLM/Qwen3, https://huggingface.co/Qwen/Qwen3-235B-A22B
  blog post: https://qwenlm.github.io/blog/qwen3/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)

  ```yaml
  Title: Qwen3-Next-80B-A3B (model card and blog post)
  model family: Qwen
  date created: 2025-09-10
  organization: Alibaba Cloud
  innovation: Mixes Gated DeltaNet with gated attention and a very sparse Mixture-of-Experts, so the base model beats Qwen3-32B at a tenth of the training cost and ten times the throughput on long inputs.
  pretraining architecture: Hybrid decoder (Gated DeltaNet and gated attention), Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for instruction following and reasoning
  training corpus: 15T tokens
  number of parameters: 80B total, 3B activated
  maximum number of parameters (in million): 80000
  extension: Qwen3-Next-80B-A3B Base, Instruct and Thinking
  application: Long documents, chat, reasoning
  has source code: https://github.com/QwenLM/Qwen3, https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Qwen3-Omni](https://arxiv.org/abs/2509.17765)

  ```yaml
  Title: Qwen3-Omni Technical Report
  model family: Qwen
  date created: 2025-09-22
  organization: Alibaba Cloud
  innovation: Understands text, images, audio and video and answers in text or real-time speech without losing single-modality quality; a multi-codebook Talker and a light convolutional decoder start streaming speech from the first frame.
  pretraining architecture: Decoder (Thinker-Talker), Mixture-of-Experts with audio and vision encoders
  pretraining task: Causal language modeling over text, image, audio and video
  fine-tuning task: Supervised fine-tuning, distillation, Reinforcement learning (GSPO), Direct Preference Optimization (Talker)
  training corpus: About 2 trillion multimodal tokens in the second pre-training stage; audio encoder trained on 20 million hours of audio
  tokenization: Byte-level BPE, vocabulary of 151,643
  number of parameters: About 35B in total (Thinker 30B, 3B activated)
  maximum number of parameters (in million): 35000
  extension: Qwen3-Omni-Thinking, Qwen3-Omni-Captioner
  application: Voice assistants, speech recognition, audio captioning, audio-visual understanding
  has source code: https://github.com/QwenLM/Qwen3-Omni, https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen3-VL](https://arxiv.org/abs/2511.21631)

  ```yaml
  Title: Qwen3-VL Technical Report
  model family: Qwen
  date created: 2025-09-23
  organization: Alibaba Cloud
  innovation: Natively handles 256K tokens of mixed text, images and video; DeepStack feeds several levels of vision features into the language model, and text-based timestamps improve the placing of events in video.
  pretraining architecture: Decoder (dense and Mixture-of-Experts variants) with vision encoder
  pretraining task: Causal language modeling over text, image and video
  fine-tuning task: Supervised fine-tuning, distillation, Reinforcement learning (SAPO)
  number of parameters: 2B, 4B, 8B, 32B, 30B (3B activated), 235B (22B activated)
  maximum number of parameters (in million): 235000
  extension: Qwen3-VL-Instruct, Qwen3-VL-Thinking
  application: Document and video understanding, visual mathematics, visual agents, coding from images
  has source code: https://github.com/QwenLM/Qwen3-VL, https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Thinking
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Tongyi DeepResearch](https://arxiv.org/abs/2510.24701)

  ```yaml
  Title: Tongyi DeepResearch Technical Report
  model family: Qwen
  date created: 2025-10-28
  organization: Alibaba Cloud
  innovation: An agent model for long web research tasks, trained end to end with agentic mid-training and post-training on fully synthetic data that needs no human annotation.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (continued training of Qwen3-30B-A3B-Base)
  fine-tuning task: Supervised fine-tuning, on-policy Reinforcement learning (adapted GRPO)
  training corpus: Automatically synthesised agentic data
  number of parameters: 30.5B total, 3.3B activated
  maximum number of parameters (in million): 30500
  application: Deep research, web search, information seeking
  has source code: https://github.com/Alibaba-NLP/DeepResearch, https://huggingface.co/Alibaba-NLP/Tongyi-DeepResearch-30B-A3B
  blog post: https://tongyi-agent.github.io/blog
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)

  ```yaml
  Title: Qwen3.5-397B-A17B (model card)
  model family: Qwen
  date created: 2026-02-16
  organization: Alibaba Cloud
  innovation: First open Qwen3.5 model: natively multimodal through early fusion, with a hybrid of Gated DeltaNet linear attention and gated attention on a sparse Mixture-of-Experts, and support for 201 languages and dialects.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid Gated DeltaNet and gated attention, plus vision encoder
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement learning across large-scale agent environments
  tokenization: Vocabulary of 248,320 (padded)
  number of parameters: 397B total, 17B activated
  maximum number of parameters (in million): 397000
  extension: Qwen3.5-Plus, Qwen3.5-122B-A10B, Qwen3.5-35B-A3B, Qwen3.5-27B
  application: Agents, coding, reasoning, visual understanding
  has source code: https://huggingface.co/Qwen/Qwen3.5-397B-A17B
  blog post: https://qwen.ai/blog?id=qwen3.5
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729)

  ```yaml
  Title: Qwen3-Coder-Next Technical Report
  model family: Qwen
  date created: 2026-02-28
  organization: Alibaba Cloud
  innovation: A coding-agent model that activates only 3B of 80B parameters and learns directly from environment feedback, using large-scale synthesis of verifiable coding tasks paired with executable environments.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid attention (Qwen3-Next)
  pretraining task: Causal language modeling (continued pre-training of Qwen3-Next)
  fine-tuning task: Mid-training on agentic data, Supervised fine-tuning, Reinforcement learning
  number of parameters: 80B total, 3B activated
  maximum number of parameters (in million): 80000
  extension: Qwen3-Coder-Next-Base
  application: Coding agents, software engineering, tool use
  has source code: https://huggingface.co/Qwen/Qwen3-Coder-Next
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

  ```yaml
  Title: Qwen3.6 (model cards and blog posts)
  model family: Qwen
  date created: 2026-04-15
  organization: Alibaba Cloud
  innovation: Builds on Qwen3.5 with a focus on stable everyday coding, and adds an option to keep the model's earlier reasoning in context during iterative work.
  pretraining architecture: Hybrid decoder (Gated DeltaNet and gated attention) with vision encoder; Mixture-of-Experts in the 35B version
  pretraining task: Causal language modeling over text, image and video, multi-token prediction
  fine-tuning task: Post-training for reasoning and agentic coding
  tokenization: Vocabulary of 248,320 (padded)
  number of parameters: 27B, 35B (3B activated)
  maximum number of parameters (in million): 35000
  extension: Qwen3.6-27B, Qwen3.6-35B-A3B
  application: Agentic coding, reasoning, image and video understanding
  has source code: https://huggingface.co/Qwen/Qwen3.6-35B-A3B, https://huggingface.co/Qwen/Qwen3.6-27B
  blog post: https://qwen.ai/blog?id=qwen3.6-35b-a3b
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Qwen3.5-Omni](https://arxiv.org/abs/2604.15804)

  ```yaml
  Title: Qwen3.5-Omni Technical Report
  model family: Qwen
  date created: 2026-04-17
  organization: Alibaba Cloud
  innovation: Scales the Qwen-Omni line to hundreds of billions of parameters with a hybrid-attention Mixture-of-Experts for both Thinker and Talker, and adds ARIA, which aligns text and speech units for steadier streaming speech.
  pretraining architecture: Decoder (Thinker-Talker), Mixture-of-Experts with hybrid attention, plus audio and vision encoders
  pretraining task: Causal language modeling over text, image, audio and video
  fine-tuning task: On-policy distillation, Direct Preference Optimization
  training corpus: About 4 trillion multimodal tokens in the second pre-training stage, and over 100 million hours of audio-visual content
  tokenization: Qwen3.5 byte-level BPE, vocabulary of 250K
  number of parameters: Hundreds of billions (exact size not disclosed)
  extension: Qwen3.5-Omni-Plus, Qwen3.5-Omni-Flash
  application: Voice and video conversation, audio-visual understanding, captioning, coding from audio-visual instructions
  license: Closed source, available through API (Alibaba Cloud)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)

  ```yaml
  Title: Qwen3.8-2.4T-A95B (model card)
  model family: Qwen
  date created: 2026-08-03
  organization: Alibaba Cloud
  innovation: The first Qwen model of the Max class with open weights, aimed at long coding, research and office tasks; the open version is text-only and always reasons before answering, while the hosted Qwen3.8-Max adds image input.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid Gated DeltaNet and gated attention
  pretraining task: Causal language modeling, multi-token prediction
  tokenization: Vocabulary of 248,320 (padded)
  number of parameters: 27B, 2.4T (95B activated)
  maximum number of parameters (in million): 2400000
  extension: Qwen3.8-Max, Qwen3.8-27B, Qwen3.8-Flash-Next
  application: Coding agents, professional work, research, long-horizon tasks
  has source code: https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B, https://huggingface.co/Qwen/Qwen3.8-27B
  blog post: https://qwen.ai/blog?id=qwen3.8
  license: Qwen3.8-Max License (2.4T), Apache 2.0 (27B)
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

  ```yaml
  Title: Qwen4-35B-A3B (model card)
  model family: Qwen
  date created: 2026-12-04
  organization: Alibaba Cloud
  innovation: First open-weight Qwen4 model: a hybrid of linear and sparse attention gives a native 1M-token context with a much smaller cache, and n-gram embeddings raise quality without extra compute.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid Gated DeltaNet and Qwen Sparse Attention, plus vision encoder
  pretraining task: Causal language modeling
  tokenization: BPE, vocabulary of 248,320 (padded)
  number of parameters: 35B total, 3B activated, plus 20B of n-gram embeddings and a 2B multi-token prediction module
  maximum number of parameters (in million): 35000
  application: Local and server deployment, long-horizon agents, coding, multimodal input
  has source code: https://huggingface.co/Qwen/Qwen4-35B-A3B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

----------------------------------------
#### Mistral AI

- [Mistral 7B](https://arxiv.org/abs/2310.06825)

  ```yaml
  Title: Mistral 7B
  model family: Mistral
  date created: 2023-10-10
  organization: Mistral AI
  innovation: A 7B model that outperforms Llama 2 13B on all evaluated benchmarks, using grouped-query attention (GQA) for faster inference and sliding window attention (SWA) to handle long sequences at lower cost.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning (Mistral 7B - Instruct)
  tokenization: Byte-fallback BPE, 32,000-token vocabulary
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  extension: Mistral 7B - Instruct
  application: General text generation, chat, reasoning and code
  has source code: https://github.com/mistralai/mistral-inference, https://huggingface.co/mistralai/Mistral-7B-v0.1
  blog post: https://mistral.ai/news/announcing-mistral-7b
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mixtral 8x7B](https://arxiv.org/abs/2401.04088)

  ```yaml
  Title: Mixtral of Experts
  model family: Mistral
  date created: 2024-01-08
  organization: Mistral AI
  innovation: Sparse Mixture-of-Experts model: each layer has 8 feed-forward experts and a router picks 2 per token, so each token uses 13B of 47B parameters; it matches or beats Llama 2 70B and GPT-3.5 on most benchmarks.
  pretraining architecture: Decoder (sparse Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization (Mixtral 8x7B - Instruct)
  training corpus: Multilingual data, trained with a 32K-token context
  number of parameters: 47B total, 13B active per token
  maximum number of parameters (in million): 47000
  extension: Mixtral 8x7B - Instruct
  application: Chat, multilingual text generation, mathematics and code
  has source code: https://github.com/mistralai/mistral-inference, https://huggingface.co/mistralai/Mixtral-8x7B-v0.1
  blog post: https://mistral.ai/news/mixtral-of-experts
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Pixtral 12B](https://arxiv.org/abs/2410.07073)

  ```yaml
  Title: Pixtral 12B
  model family: Mistral
  date created: 2024-10-09
  organization: Mistral AI
  innovation: A multimodal model that adds a new vision encoder, trained from scratch, to Mistral Nemo 12B; it reads images at their native resolution and aspect ratio, and handles any number of images in a 128K-token context.
  pretraining architecture: Decoder with vision encoder (Pixtral-ViT)
  pretraining task: Causal language modeling over interleaved text and images
  fine-tuning task: Instruction tuning
  training corpus: Interleaved image and text data
  tokenization: Vocabulary of 131,072
  number of parameters: 12B decoder plus 400M vision encoder
  maximum number of parameters (in million): 12400
  extension: Pixtral Large
  application: Image understanding, document and chart question answering, multimodal chat
  has source code: https://github.com/mistralai/mistral-inference, https://huggingface.co/mistralai/Pixtral-12B-2409
  blog post: https://mistral.ai/news/pixtral-12b/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Magistral](https://arxiv.org/abs/2506.10910)

  ```yaml
  Title: Magistral
  model family: Mistral
  date created: 2025-06-12
  organization: Mistral AI
  innovation: Mistral's first reasoning models, trained with an in-house reinforcement learning pipeline rather than traces distilled from other models; RL on text alone keeps or improves multimodal understanding, instruction following and function calling.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement learning (Magistral Small also uses cold-start data from Magistral Medium)
  number of parameters: Magistral Small: 24B (Magistral Medium not disclosed)
  maximum number of parameters (in million): 24000
  extension: Magistral Medium, Magistral Small
  application: Multi-step reasoning, mathematics, coding
  has source code: https://huggingface.co/mistralai/Magistral-Small-2506
  license: Apache 2.0 (Magistral Small); Magistral Medium is closed
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Voxtral](https://arxiv.org/abs/2507.13264)

  ```yaml
  Title: Voxtral
  model family: Mistral
  date created: 2025-07-17
  organization: Mistral AI
  innovation: Adds speech understanding to Mistral's text models, so users can ask questions about recordings of up to 40 minutes while the text abilities stay intact.
  pretraining architecture: Decoder with Whisper-based audio encoder
  pretraining task: Causal language modeling over audio and text
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization (offline and online)
  training corpus: Large-scale audio and text documents
  number of parameters: 3B (Mini), 24B (Small)
  maximum number of parameters (in million): 24000
  extension: Voxtral Mini, Voxtral Small
  application: Transcription, translation, audio question answering, voice commands
  has source code: https://huggingface.co/mistralai/Voxtral-Mini-3B-2507, https://huggingface.co/mistralai/Voxtral-Small-24B-2507
  blog post: https://mistral.ai/news/voxtral/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Ministral 3](https://arxiv.org/abs/2601.08584)

  ```yaml
  Title: Ministral 3
  model family: Mistral
  date created: 2025-12-02
  organization: Mistral AI
  innovation: Small dense models for limited compute and memory, derived by Cascade Distillation, an iterative cycle of pruning and continued training with distillation; competitive after 1 to 3 trillion training tokens. All sizes understand images.
  pretraining architecture: Decoder with vision encoder
  pretraining task: Causal language modeling with knowledge distillation
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO), Online Direct Preference Optimization
  training corpus: 1 to 3 trillion tokens
  tokenization: Vocabulary of 131K
  number of parameters: 3B, 8B, 14B
  maximum number of parameters (in million): 14000
  extension: Ministral 3 Base, Instruct and Reasoning variants
  application: Edge and on-device assistants, reasoning, image understanding
  has source code: https://huggingface.co/mistralai/Ministral-3-14B-Base-2512
  blog post: https://mistral.ai/news/mistral-3
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mistral Large 3](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)

  ```yaml
  Title: Mistral Large 3 (model card and blog post)
  model family: Mistral
  date created: 2025-12-02
  organization: Mistral AI
  innovation: An open-weight multimodal Mixture-of-Experts model trained from scratch, pairing a 673B language model with a 2.5B vision encoder and a 256K-token context window.
  pretraining architecture: Decoder, granular Mixture-of-Experts with vision encoder
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Instruction tuning
  number of parameters: 675B total, 41B activated
  maximum number of parameters (in million): 675000
  hardware used: NVIDIA H200 GPUs
  hardware information: Trained on 3,000 GPUs.
  extension: Mistral Large 3 Base and Instruct
  application: Long documents, enterprise assistants, agents, multilingual chat
  has source code: https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512
  blog post: https://mistral.ai/news/mistral-3
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Devstral 2](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512)

  ```yaml
  Title: Devstral 2 (model card)
  model family: Mistral
  date created: 2025-12-09
  organization: Mistral AI
  innovation: Models for software engineering agents that explore codebases with tools and edit several files at once, released alongside the Mistral Vibe command-line coding agent.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning for agentic coding
  number of parameters: 24B, 123B
  maximum number of parameters (in million): 123000
  extension: Devstral Small 2
  application: Software engineering agents, code assistants
  has source code: https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512, https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512
  blog post: https://mistral.ai/news/devstral-2-vibe-cli
  license: Modified MIT license (123B), Apache 2.0 (24B)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603)

  ```yaml
  Title: Mistral Small 4 (model card)
  model family: Mistral
  date created: 2026-03-16
  organization: Mistral AI
  innovation: Merges Mistral AI's instruction, reasoning (Magistral) and coding (Devstral) lines into one multimodal model whose reasoning effort can be set for each request.
  pretraining architecture: Decoder, Mixture-of-Experts with vision encoder
  pretraining task: Causal language modeling over text and images
  number of parameters: 119B total, 6.5B activated
  maximum number of parameters (in million): 119000
  application: Chat, coding agents, document understanding, reasoning
  has source code: https://huggingface.co/mistralai/Mistral-Small-4-119B-2603
  blog post: https://mistral.ai/news/mistral-small-4/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mistral Medium 3.5](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B)

  ```yaml
  Title: Mistral Medium 3.5 (model card and blog post)
  model family: Mistral
  date created: 2026-04-29
  organization: Mistral AI
  innovation: Mistral's first flagship to merge instruction following, reasoning and coding in one set of weights, with reasoning effort set per request; it is dense rather than a Mixture-of-Experts.
  pretraining architecture: Decoder with vision encoder
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Post-training for instruction following, reasoning and coding
  number of parameters: 128B
  maximum number of parameters (in million): 128000
  application: Chat, reasoning, remote coding agents, image understanding
  has source code: https://huggingface.co/mistralai/Mistral-Medium-3.5-128B
  blog post: https://mistral.ai/news/vibe-remote-agents-mistral-medium-3-5
  license: Modified MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B)

  ```yaml
  Title: Mistral Large 4 (model card and technical report)
  model family: Mistral
  date created: 2026-10-06
  organization: Mistral AI
  innovation: Mistral AI's largest model, trained from scratch in its own European datacenters; it unifies instruction following, reasoning, coding and agents in one natively multimodal model fluent in more than 160 languages.
  pretraining architecture: Decoder, Mixture-of-Experts with vision encoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning, Reinforcement learning
  number of parameters: About 1T total, 49B activated (52B with embeddings and output layers)
  maximum number of parameters (in million): 1000000
  hardware used: 3,800 NVIDIA Grace Blackwell GPUs
  application: Coding, cybersecurity, finance, law, visual grounding, agents
  has source code: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B
  blog post: https://mistral.ai/news/mistral-large-4/
  license: Mistral Ecosystem Open-Weight License (modified MIT)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mistral 5 Flash Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)

  ```yaml
  Title: Mistral 5 Flash Preview (model card)
  model family: Mistral
  date created: 2026-12-17
  organization: Mistral AI
  innovation: The first Mistral model pre-trained jointly with NVIDIA, through the Nemotron Coalition; it is part of the NemoChonk family and offers a 1M-token context with selectable reasoning effort.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling over text and images
  number of parameters: 422.1B total, 24.1B activated
  maximum number of parameters (in million): 422100
  extension: Mistral 5 Nano Preview
  application: Coding copilots, agents, long documents
  has source code: https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview, https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
  license: Mistral 5 Ecosystem Open-Weight License
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### DeepSeek-AI

- [DeepSeek-Coder](https://arxiv.org/abs/2401.14196)

  ```yaml
  Title: DeepSeek-Coder: When the Large Language Model Meets Programming -- The Rise of Code Intelligence
  model family: DeepSeek
  date created: 2023-11-02
  organization: DeepSeek-AI
  innovation: Code models trained from scratch on repository-level data, with files ordered by their dependencies, plus a fill-in-the-middle objective that improves code completion inside existing files.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, fill-in-the-middle
  fine-tuning task: Instruction tuning
  training corpus: 2 trillion tokens covering 87 programming languages
  optimizer: AdamW
  tokenization: BPE, vocabulary of 32,000
  number of parameters: 1.3B, 6.7B, 33B
  maximum number of parameters (in million): 33000
  hardware used: NVIDIA A100 and H800 GPUs
  extension: DeepSeek-Coder-Instruct, DeepSeek-Coder-v1.5 7B
  application: Code generation, completion and infilling
  has source code: https://github.com/deepseek-ai/DeepSeek-Coder, https://huggingface.co/deepseek-ai/deepseek-coder-33b-base
  license: DeepSeek License (commercial use permitted)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek LLM](https://arxiv.org/abs/2401.02954)

  ```yaml
  Title: DeepSeek LLM: Scaling Open-Source Language Models with Longtermism
  model family: DeepSeek
  date created: 2024-01-05
  organization: DeepSeek-AI
  innovation: Revisits scaling laws to choose model and data scale, then trains 7B and 67B models on 2 trillion tokens of mostly Chinese and English text; the 67B model outperforms Llama 2 70B on code, mathematics and reasoning.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 2 trillion tokens, primarily Chinese and English
  optimizer: AdamW
  tokenization: Byte-level BPE
  number of parameters: 7B, 67B
  maximum number of parameters (in million): 67000
  extension: DeepSeek LLM Chat
  application: Chat, code, mathematics
  has source code: https://huggingface.co/deepseek-ai/deepseek-llm-67b-base
  license: MIT (code), DeepSeek Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeekMoE](https://arxiv.org/abs/2401.06066)

  ```yaml
  Title: DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models
  model family: DeepSeek
  date created: 2024-01-11
  organization: DeepSeek-AI
  innovation: A Mixture-of-Experts architecture that splits experts into many finer-grained ones and isolates a few always-active shared experts, so experts specialise more; DeepSeekMoE 16B matches LLaMA2 7B with only about 40% of the computation.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning (DeepSeekMoE Chat)
  training corpus: 2T tokens of a large-scale multilingual corpus
  optimizer: AdamW
  tokenization: Byte-level BPE trained with the HuggingFace Tokenizers library
  number of parameters: 2B, 16B (2.8B activated), 145B (preliminary)
  maximum number of parameters (in million): 145000
  hardware used: NVIDIA A100 and H800 GPUs
  extension: DeepSeekMoE 16B Chat
  application: Text generation, chat, efficient sparse inference
  has source code: https://github.com/deepseek-ai/DeepSeek-MoE, https://huggingface.co/deepseek-ai/deepseek-moe-16b-base
  license: MIT (code), DeepSeek Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeekMath](https://arxiv.org/abs/2402.03300)

  ```yaml
  Title: DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
  model family: DeepSeek
  date created: 2024-02-05
  organization: DeepSeek-AI
  innovation: Continues pre-training a code model on 120B math tokens mined from Common Crawl, and introduces Group Relative Policy Optimization (GRPO), a PPO variant without a value model that later became the standard RL method for reasoning models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning on mathematical instruction data, Reinforcement learning (GRPO)
  training corpus: DeepSeekMath Corpus of 120B math-related tokens from Common Crawl, plus natural language and code data (500B tokens of continued pre-training)
  optimizer: AdamW
  tokenization: DeepSeek tokenizer, vocabulary of 100K
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  extension: DeepSeekMath-Instruct, DeepSeekMath-RL
  application: Mathematical reasoning and problem solving
  has source code: https://github.com/deepseek-ai/DeepSeek-Math, https://huggingface.co/deepseek-ai/deepseek-math-7b-base
  license: MIT (code), DeepSeek Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-V2](https://arxiv.org/abs/2405.04434)

  ```yaml
  Title: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model
  model family: DeepSeek
  date created: 2024-05-07
  organization: DeepSeek-AI
  innovation: Introduces Multi-head Latent Attention (MLA), which compresses the KV cache, together with the DeepSeekMoE architecture; compared with DeepSeek 67B it saves 42.5% of training costs and reduces the KV cache by 93.3%, with 128K context.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  training corpus: 8.1T tokens from a high-quality, multi-source corpus
  optimizer: AdamW
  tokenization: Byte-level BPE (same tokenizer as DeepSeek 67B)
  number of parameters: 236B total, 21B activated per token
  maximum number of parameters (in million): 236000
  hardware used: NVIDIA H800 GPUs
  extension: DeepSeek-V2-Chat, DeepSeek-V2-Lite
  application: Chat, mathematics and code
  has source code: https://github.com/deepseek-ai/DeepSeek-V2, https://huggingface.co/deepseek-ai/DeepSeek-V2
  license: MIT (code), DeepSeek Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-Coder-V2](https://arxiv.org/abs/2406.11931)

  ```yaml
  Title: DeepSeek-Coder-V2: Breaking the Barrier of Closed-Source Models in Code Intelligence
  model family: DeepSeek
  date created: 2024-06-17
  organization: DeepSeek-AI
  innovation: Mixture-of-Experts code model continued from a DeepSeek-V2 checkpoint with 6 trillion more tokens, expanding support from 86 to 338 programming languages and the context from 16K to 128K tokens.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling, Fill-in-the-middle (16B)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  training corpus: An additional 6 trillion tokens of code, mathematics and natural language
  optimizer: AdamW
  tokenization: Same tokenizer as DeepSeek-V2
  number of parameters: 16B (2.4B active), 236B (21B active)
  maximum number of parameters (in million): 236000
  extension: DeepSeek-Coder-V2-Lite
  application: Code generation, code completion, mathematics
  has source code: https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Instruct
  license: MIT (code), DeepSeek Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-V3](https://arxiv.org/abs/2412.19437)

  ```yaml
  Title: DeepSeek-V3 Technical Report
  model family: DeepSeek
  date created: 2024-12-27
  organization: DeepSeek-AI
  innovation: 671B Mixture-of-Experts model with Multi-head Latent Attention, auxiliary-loss-free load balancing, a multi-token prediction objective and FP8 mixed-precision training; the full training took only 2.788M H800 GPU hours.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling, Multi-token prediction
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO), distillation of reasoning from DeepSeek-R1
  training corpus: 14.8T diverse, high-quality tokens
  optimizer: AdamW
  tokenization: Byte-level BPE, 128K vocabulary
  number of parameters: 671B total, 37B activated per token
  maximum number of parameters (in million): 671000
  hardware used: NVIDIA H800 GPUs
  hardware information: 2.664M H800 GPU hours for pre-training and 2.788M in total.
  extension: DeepSeek-V3 Chat
  application: Chat, mathematics, code
  has source code: https://github.com/deepseek-ai/DeepSeek-V3, https://huggingface.co/deepseek-ai/DeepSeek-V3
  blog post: https://api-docs.deepseek.com/news/news1226
  license: MIT (code), DeepSeek Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

  ```yaml
  Title: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
  model family: DeepSeek
  date created: 2025-01-22
  organization: DeepSeek-AI
  innovation: Shows that reasoning can be incentivised through reinforcement learning alone: R1-Zero, trained with large-scale RL (GRPO) without supervised fine-tuning, develops long chains of thought and self-verification; R1 adds cold-start data and multi-stage training, and its reasoning is distilled into smaller dense models.
  pretraining architecture: Decoder (Mixture-of-Experts, built on DeepSeek-V3-Base)
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement learning (GRPO), cold-start supervised fine-tuning, rejection sampling
  number of parameters: 671B total, 37B activated per token
  maximum number of parameters (in million): 671000
  hardware used: NVIDIA H800 GPUs
  hardware information: DeepSeek-R1-Zero RL training used 64 x 8 H800 GPUs for about 198 hours.
  extension: DeepSeek-R1-Zero, distilled Qwen- and Llama-based dense models
  application: Mathematics, coding and multi-step reasoning
  has source code: https://github.com/deepseek-ai/DeepSeek-R1, https://huggingface.co/deepseek-ai/DeepSeek-R1
  blog post: https://api-docs.deepseek.com/news/news250120
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-Prover-V2](https://arxiv.org/abs/2504.21801)

  ```yaml
  Title: DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition
  model family: DeepSeek
  date created: 2025-04-30
  organization: DeepSeek-AI
  innovation: Proves theorems in Lean 4 by having DeepSeek-V3 split hard problems into subgoals, solving those with a smaller prover, and using the combined proofs and reasoning as the starting point for reinforcement learning.
  pretraining architecture: Decoder, Mixture-of-Experts (671B); decoder (7B)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  number of parameters: 7B, 671B
  maximum number of parameters (in million): 671000
  application: Formal theorem proving in Lean 4
  has source code: https://github.com/deepseek-ai/DeepSeek-Prover-V2, https://huggingface.co/deepseek-ai/DeepSeek-Prover-V2-671B
  license: DeepSeek Model License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570)

  ```yaml
  Title: DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning
  model family: DeepSeek
  date created: 2025-11-27
  organization: DeepSeek-AI
  innovation: Rewards rigorous proofs instead of correct final answers: a trained verifier scores each proof, and the generator learns to find and fix flaws in its own work first.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (post-training of DeepSeek-V3.2-Exp-Base)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  training corpus: 17,503 proof problems for reinforcement learning
  number of parameters: 685B
  maximum number of parameters (in million): 685000
  application: Theorem proving, competition mathematics
  has source code: https://github.com/deepseek-ai/DeepSeek-Math-V2, https://huggingface.co/deepseek-ai/DeepSeek-Math-V2
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)

  ```yaml
  Title: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
  model family: DeepSeek
  date created: 2025-12-02
  organization: DeepSeek-AI
  innovation: Introduces DeepSeek Sparse Attention (DSA) to cut long-context cost, scales post-training reinforcement learning and synthesises large-scale agentic tasks; the high-compute DeepSeek-V3.2-Speciale reached gold-medal level at the 2025 IMO and IOI.
  pretraining architecture: Decoder (Mixture-of-Experts with DeepSeek Sparse Attention)
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement learning, large-scale agentic task synthesis
  training corpus: Continued pre-training on long (128K-token) sequences to adapt to sparse attention
  number of parameters: 685B (Hugging Face checkpoint)
  maximum number of parameters (in million): 685000
  hardware used: NVIDIA H800 GPUs
  extension: DeepSeek-V3.2-Speciale
  application: Reasoning, agents, long-context tasks
  has source code: https://huggingface.co/deepseek-ai/DeepSeek-V3.2
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-V4](https://arxiv.org/abs/2606.19348)

  ```yaml
  Title: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence
  model family: DeepSeek
  date created: 2026-04-26
  organization: DeepSeek-AI
  innovation: Makes one-million-token contexts affordable with a hybrid of Compressed Sparse Attention and Heavily Compressed Attention: V4-Pro needs 27% of the per-token compute and 10% of the KV cache of DeepSeek-V3.2; also adds manifold-constrained hyper-connections (mHC).
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid compressed sparse attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO), on-policy distillation from domain experts
  training corpus: 32T tokens (Flash), 33T tokens (Pro)
  optimizer: Muon
  tokenization: DeepSeek-V3 tokenizer, vocabulary of 128K
  number of parameters: 284B (13B activated, Flash), 1.6T (49B activated, Pro)
  maximum number of parameters (in million): 1600000
  extension: DeepSeek-V4-Pro, DeepSeek-V4-Flash
  application: Long-context reasoning, coding, agentic tasks
  has source code: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro, https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)

  ```yaml
  Title: DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression
  model family: DeepSeek
  date created: 2026-09-17
  organization: DeepSeek-AI
  innovation: A multimodal model whose Causal Encoder-Decoder design activates 8B parameters when reading input and 16B when generating, and which shrinks the global KV cache to 890 bytes per token, about a quarter of DeepSeek-V4-Flash.
  pretraining architecture: Causal Encoder-Decoder, Mixture-of-Experts with compressed sparse attention
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, on-policy distillation
  training corpus: 45T tokens of multimodal data
  optimizer: Muon (head-wise)
  number of parameters: 552B backbone, 16B activated in decoding and 8B in prefill
  maximum number of parameters (in million): 552000
  application: Long-horizon agents, multimodal tasks, long context (1M tokens)
  has source code: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### EPFL

- [Meditron](https://arxiv.org/abs/2311.16079)

  ```yaml
  Title: MEDITRON-70B: Scaling Medical Pretraining for Large Language Models
  model family: Llama
  date created: 2023-11-27
  organization: EPFL
  innovation: Extended open medical pre-training to 70B parameters by adapting Llama 2 to a curated corpus of medical papers and clinical practice guidelines.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (continued pre-training of Llama 2)
  fine-tuning task: Supervised fine-tuning on medical benchmarks
  training corpus: GAP-Replay, 48.1B tokens (clinical guidelines, PubMed papers and abstracts, general replay data)
  optimizer: AdamW
  tokenization: Byte-pair encoding with SentencePiece (Llama tokenizer)
  number of parameters: 7B, 70B
  maximum number of parameters (in million): 70000
  hardware used: NVIDIA A100 GPUs
  hardware information: In-house cluster of 16 nodes with 128 GPUs in total.
  application: Medical question answering, clinical decision support research
  has source code: https://github.com/epfLLM/meditron, https://huggingface.co/epfl-llm/meditron-70b
  license: Llama 2 Community License Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Carnegie Mellon University, and Princeton University

- [Mamba](https://arxiv.org/abs/2312.00752)

  ```yaml
  Title: Mamba: Linear-Time Sequence Modeling with Selective State Spaces
  model family: Mamba
  date created: 2023-12-01
  organization: Carnegie Mellon University, Princeton University
  innovation: Selective state space model whose parameters depend on the input, so it can choose what to remember or forget; a simple attention-free architecture with linear-time scaling in sequence length that matches Transformers twice its size on language modeling.
  pretraining architecture: Selective state space model (attention-free)
  pretraining task: Causal language modeling
  training corpus: The Pile, 300B tokens
  optimizer: Adam
  tokenization: GPT-NeoX tokenizer
  number of parameters: 130M, 370M, 790M, 1.4B, 2.8B
  maximum number of parameters (in million): 2800
  hardware used: NVIDIA A100 GPUs
  application: Language, audio and genomics sequence modeling
  has source code: https://github.com/state-spaces/mamba, https://huggingface.co/state-spaces/mamba-2.8b
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Mamba-2](https://arxiv.org/abs/2405.21060)

  ```yaml
  Title: Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality
  model family: Mamba
  date created: 2024-05-31
  organization: Carnegie Mellon University, Princeton University
  innovation: Shows that state space models and variants of attention are closely related through structured matrices (state space duality); uses this to design Mamba-2, whose core layer is 2 to 8 times faster than Mamba while staying competitive with Transformers.
  pretraining architecture: Selective state space model (SSD layer)
  pretraining task: Causal language modeling
  training corpus: The Pile, 300B tokens
  optimizer: AdamW
  tokenization: GPT-NeoX tokenizer
  number of parameters: 130M, 370M, 780M, 1.3B, 2.7B
  maximum number of parameters (in million): 2700
  application: Efficient sequence modeling
  has source code: https://github.com/state-spaces/mamba, https://huggingface.co/state-spaces/mamba2-2.7b
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), state space model
  ```

----------------------------------------
#### LLM360

- [Amber and CrystalCoder](https://arxiv.org/abs/2312.06550)

  ```yaml
  Title: LLM360: Towards Fully Transparent Open-Source LLMs
  model family: LLM360
  date created: 2023-12-11
  organization: LLM360
  innovation: Launched the LLM360 effort to open the whole training process: code, exact data sequence, metrics and hundreds of intermediate checkpoints, 360 of them for Amber alone.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization (AmberChat, AmberSafe)
  training corpus: 1.25T tokens (Amber), 1.4T tokens of English and code (CrystalCoder)
  optimizer: AdamW
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: NVIDIA A100 80GB GPUs
  hardware information: Amber was trained on a cluster of 56 DGX A100 nodes, using 224 GPUs.
  extension: AmberChat, AmberSafe, CrystalChat
  application: Research on training dynamics, text and code generation
  has source code: https://huggingface.co/LLM360/Amber, https://huggingface.co/LLM360/CrystalCoder
  blog post: https://www.llm360.ai
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Google DeepMind

- [Gemini 1.0](https://arxiv.org/abs/2312.11805)

  ```yaml
  Title: Gemini: A Family of Highly Capable Multimodal Models
  model family: Gemini
  date created: 2023-12-19
  organization: Google DeepMind
  innovation: Natively multimodal family (Ultra, Pro, Nano) trained jointly on text, image, audio and video with a 32K context; Gemini Ultra was reported as the first model to reach human-expert performance on MMLU.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: Multimodal and multilingual data from web documents, books and code, including image, audio and video data
  tokenization: SentencePiece
  number of parameters: Nano-1: 1.8B, Nano-2: 3.25B (Ultra and Pro not disclosed)
  hardware used: TPUv4, TPUv5e
  extension: Gemini Ultra, Gemini Pro, Gemini Nano
  application: Multimodal chat, reasoning, coding, on-device assistants
  blog post: https://blog.google/technology/ai/google-gemini-ai/
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Griffin](https://arxiv.org/abs/2402.19427)

  ```yaml
  Title: Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models
  model family: Gemma
  date created: 2024-02-29
  organization: Google DeepMind
  innovation: Introduces Hawk, an RNN with a new gated linear recurrence (RG-LRU), and Griffin, which mixes that recurrence with local attention; Griffin matches Llama 2 while trained on over six times fewer tokens and has lower latency and higher throughput at inference.
  pretraining architecture: Hybrid recurrent (RG-LRU) and local attention
  pretraining task: Causal language modeling
  training corpus: 300B tokens
  optimizer: AdamW
  number of parameters: Up to 14B
  maximum number of parameters (in million): 14000
  hardware used: TPU v3
  extension: Hawk, RecurrentGemma (2B, 9B)
  application: Efficient long-sequence language modeling
  has source code: https://github.com/google-deepmind/recurrentgemma, https://huggingface.co/google/recurrentgemma-9b
  license: Gemma Terms of Use (RecurrentGemma weights)
  research problem: Large Language Models (LLMs), transformer model, recurrent model
  ```

- [Gemini 1.5](https://arxiv.org/abs/2403.05530)

  ```yaml
  Title: Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context
  model family: Gemini
  date created: 2024-03-08
  organization: Google DeepMind
  innovation: Compute-efficient multimodal mixture-of-experts model that can recall and reason over millions of tokens of context, with near-perfect retrieval in evaluations of up to 10 million tokens.
  pretraining architecture: Decoder (sparse Mixture-of-Experts)
  pretraining task: Causal language modeling
  training corpus: Multimodal and multilingual data, including web documents, code, image, audio and video
  hardware used: TPUv4
  hardware information: Trained on multiple 4096-chip pods of TPUv4 accelerators distributed across multiple datacenters.
  extension: Gemini 1.5 Pro, Gemini 1.5 Flash
  application: Long-document, long-video and large-codebase understanding
  blog post: https://blog.google/technology/ai/google-gemini-next-generation-model-february-2024/
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gemma](https://arxiv.org/abs/2403.08295)

  ```yaml
  Title: Gemma: Open Models Based on Gemini Research and Technology
  model family: Gemma
  date created: 2024-03-13
  organization: Google DeepMind
  innovation: Lightweight open models built from the research and technology behind Gemini, released as pretrained and instruction-tuned checkpoints.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: 3T (2B) and 6T (7B) tokens of primarily English web documents, mathematics and code
  tokenization: SentencePiece (subset of the Gemini tokenizer) with split digits
  number of parameters: 2B, 7B
  maximum number of parameters (in million): 7000
  hardware used: TPUv5e
  hardware information: TPUv5e pods of 256 chips configured as a 16 x 16 torus.
  extension: Gemma instruction-tuned models
  application: Text generation, chat, code and mathematics on modest hardware
  has source code: https://github.com/google-deepmind/gemma, https://huggingface.co/google/gemma-7b
  blog post: https://blog.google/technology/developers/gemma-open-models/
  license: Gemma Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [CodeGemma](https://arxiv.org/abs/2406.11409)

  ```yaml
  Title: CodeGemma: Open Code Models Based on Gemma
  model family: Gemma
  date created: 2024-06-17
  organization: Google DeepMind
  innovation: Adapts Gemma to code, with a 2B model tuned for fast infilling in editors and 7B models that balance code completion with natural language instructions.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling with fill-in-the-middle (continued training of Gemma)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning from human feedback
  training corpus: 500B to 1T tokens, mostly code
  number of parameters: 2B, 7B
  maximum number of parameters (in million): 7000
  extension: CodeGemma 2B, CodeGemma 7B, CodeGemma 7B Instruct
  application: Code completion, code generation, coding assistants
  has source code: https://huggingface.co/google/codegemma-7b
  license: Gemma Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gemma 2](https://arxiv.org/abs/2408.00118)

  ```yaml
  Title: Gemma 2: Improving Open Language Models at a Practical Size
  model family: Gemma
  date created: 2024-07-31
  organization: Google DeepMind
  innovation: Open models from 2B to 27B that interleave local and global attention and use grouped-query attention; the 2B and 9B models are trained with knowledge distillation instead of plain next-token prediction.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Knowledge distillation (2B and 9B)
  training corpus: 13T (27B), 8T (9B) and 2T (2B) tokens of primarily English data
  tokenization: SentencePiece tokenizer shared with Gemma 1 and Gemini, 256K vocabulary
  number of parameters: 2B, 9B, 27B
  maximum number of parameters (in million): 27000
  hardware used: TPUv5p (27B), TPUv4 (9B), TPUv5e (2B)
  hardware information: 6,144 TPUv5p chips for 27B, 4,096 TPUv4 chips for 9B and 512 TPUv5e chips for 2B.
  extension: Gemma 2 instruction-tuned models
  application: Text generation and chat on practical hardware
  has source code: https://github.com/google-deepmind/gemma, https://huggingface.co/google/gemma-2-27b
  blog post: https://blog.google/technology/developers/google-gemma-2/
  license: Gemma Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gemma 3](https://arxiv.org/abs/2503.19786)

  ```yaml
  Title: Gemma 3 Technical Report
  model family: Gemma
  date created: 2025-03-25
  organization: Google DeepMind
  innovation: Adds vision understanding, wider language coverage and at least 128K context; raises the ratio of local to global attention layers with short local spans to cut KV-cache memory, and trains with distillation.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Knowledge distillation
  training corpus: 14T (27B), 12T (12B), 4T (4B) and 2T (1B) tokens of text and images
  tokenization: SentencePiece tokenizer shared with Gemini 2.0
  number of parameters: 1B, 4B, 12B, 27B
  maximum number of parameters (in million): 27000
  hardware used: TPUv5p (27B), TPUv4 (12B), TPUv5e (1B, 4B)
  extension: Gemma 3 instruction-tuned models
  application: Multilingual and multimodal chat on a single accelerator
  has source code: https://github.com/google-deepmind/gemma, https://huggingface.co/google/gemma-3-27b-pt
  blog post: https://blog.google/technology/developers/gemma-3/
  license: Gemma Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gemini 2.5](https://arxiv.org/abs/2507.06261)

  ```yaml
  Title: Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities
  model family: Gemini
  date created: 2025-03-25
  organization: Google DeepMind
  innovation: Sparse Mixture-of-Experts thinking models that reason before answering, natively multimodal with long context up to 1M tokens; the first model family trained on TPUv5p.
  pretraining architecture: Decoder (sparse Mixture-of-Experts)
  pretraining task: Causal language modeling
  hardware used: TPUv5p
  hardware information: Synchronous data-parallel training over multiple 8960-chip TPUv5p pods distributed across datacenters.
  extension: Gemini 2.5 Pro, Gemini 2.5 Flash, Gemini 2.5 Flash-Lite
  application: Reasoning, coding, long-context multimodal understanding, agents
  blog post: https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/
  license: Closed source, accessible through API
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gemma 3n](https://ai.google.dev/gemma/docs/gemma-3n/model_card)

  ```yaml
  Title: Gemma 3n (model card and developer guide)
  model family: Gemma
  date created: 2025-06-26
  organization: Google DeepMind
  innovation: Built for phones and laptops: a smaller model is nested inside the larger one, and per-layer embeddings stay outside accelerator memory, so 5B and 8B models run in about 2 and 3 GB.
  pretraining architecture: Decoder with nested MatFormer layers and per-layer embeddings, vision and audio encoders
  pretraining task: Causal language modeling over text, image, audio and video
  fine-tuning task: Instruction tuning
  training corpus: About 11 trillion tokens
  number of parameters: 5B (E2B), 8B (E4B)
  maximum number of parameters (in million): 8000
  hardware used: TPUv4p, TPUv5p and TPUv5e
  extension: Gemma 3n E2B, Gemma 3n E4B
  application: On-device assistants, speech recognition and translation, image understanding
  has source code: https://huggingface.co/google/gemma-3n-E4B-it
  blog post: https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/
  license: Gemma Terms of Use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Gemma 4](https://arxiv.org/abs/2607.02770)

  ```yaml
  Title: Gemma 4 Technical Report
  model family: Gemma
  date created: 2026-04-02
  organization: Google DeepMind
  innovation: Open, natively multimodal models with a thinking mode and improved vision and audio encoders; the 12B model drops encoders altogether and reads raw image patches and audio directly.
  pretraining architecture: Decoder (dense and Mixture-of-Experts variants) with sliding-window and global attention
  pretraining task: Causal language modeling over text, image and audio
  fine-tuning task: Instruction tuning
  training corpus: Web documents in over 140 languages, code, mathematics, images and audio
  tokenization: SentencePiece, vocabulary of 262K
  number of parameters: E2B (2.3B effective), E4B (4.5B effective), 12B, 26B (3.8B activated), 31B
  maximum number of parameters (in million): 31000
  hardware used: TPU v4 and TPU v6e
  hardware information: Pre-training used 4,096 to 12,288 TPU chips per model.
  extension: MedGemma 2, DiffusionGemma
  application: On-device and server chat, reasoning, coding, image and audio understanding
  has source code: https://huggingface.co/google/gemma-4-31B
  blog post: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [DiffusionGemma](https://arxiv.org/abs/2608.00146)

  ```yaml
  Title: DiffusionGemma Technical Report
  model family: Gemma
  date created: 2026-06-10
  organization: Google DeepMind
  innovation: Fine-tunes the Gemma 4 Mixture-of-Experts model into a text diffusion model that refines blocks of 256 tokens in parallel, reaching roughly 1,500 output tokens per second on one H100 at some cost in quality.
  pretraining architecture: Discrete diffusion, Mixture-of-Experts transformer
  pretraining task: Bidirectional denoising (discrete diffusion)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning with sampler distillation
  training corpus: Fewer than 10% of the training tokens of the starting Gemma 4 model
  tokenization: Vocabulary of 262K
  number of parameters: 25.2B total, 3.8B activated
  maximum number of parameters (in million): 25200
  application: Very fast text generation, reasoning, multimodal input
  has source code: https://huggingface.co/google/diffusiongemma-26B-A4B-it
  blog post: https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, diffusion model
  ```

----------------------------------------
#### Upstage

- [SOLAR 10.7B](https://arxiv.org/abs/2312.15166)

  ```yaml
  Title: SOLAR 10.7B: Scaling Large Language Models with Simple yet Effective Depth Up-Scaling
  model family: Solar
  date created: 2023-12-23
  organization: Upstage
  innovation: Introduced depth up-scaling, which duplicates layers of a smaller pre-trained model and continues pre-training, as a simpler way to grow a model than Mixture-of-Experts.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (continued pre-training from Mistral 7B weights)
  fine-tuning task: Instruction tuning, Direct Preference Optimization
  training corpus: Fine-tuning on Alpaca-GPT4, OpenOrca, Orca DPO Pairs, UltraFeedback and synthetic mathematics data
  number of parameters: 10.7B
  maximum number of parameters (in million): 10700
  extension: SOLAR 10.7B-Instruct
  application: Chat, text generation, base for fine-tuning
  has source code: https://huggingface.co/upstage/SOLAR-10.7B-v1.0
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Solar Open](https://arxiv.org/abs/2601.07022)

  ```yaml
  Title: Solar Open Technical Report
  model family: Solar
  date created: 2026-01-11
  organization: Upstage
  innovation: A Korean and English model that makes up for scarce Korean data with 4.5T tokens of synthetic data and a staged curriculum, and trains its reasoning with SnapPO, a reinforcement learning framework that separates generation, scoring and training.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (SnapPO with GSPO), Direct Preference Optimization
  training corpus: About 20 trillion tokens
  optimizer: AdamW
  tokenization: BPE, vocabulary of 196,608
  number of parameters: 102B total, 12B activated
  maximum number of parameters (in million): 102000
  hardware used: 480 NVIDIA B200 GPUs
  application: Korean and English chat, reasoning, finance, law and medicine
  has source code: https://huggingface.co/upstage/Solar-Open-100B
  license: Upstage Solar License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Solar Open 2](https://arxiv.org/abs/2607.20062)

  ```yaml
  Title: Solar Open 2 Technical Report
  model family: Solar
  date created: 2026-07-22
  organization: Upstage
  innovation: A model for long agent runs that reaches a 1M-token context by placing one softmax attention layer among every three linear-attention layers, without positional encoding; twelve domain specialists are merged into one model by multi-teacher on-policy distillation.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid linear and softmax attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, multi-teacher on-policy distillation
  training corpus: 10T tokens refined from a 20T-token pool, plus 1T tokens of intensive pre-training
  tokenization: Byte-level BPE, vocabulary of 196,608
  number of parameters: 250B total, 15B activated
  maximum number of parameters (in million): 250000
  application: Long-horizon agents, office work, coding, Korean and English
  has source code: https://huggingface.co/upstage/Solar-Open2-250B
  license: Upstage Solar License
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

----------------------------------------
#### Singapore University of Technology and Design

- [TinyLlama](https://arxiv.org/abs/2401.02385)

  ```yaml
  Title: TinyLlama: An Open-Source Small Language Model
  model family: LLaMa
  date created: 2024-01-04
  organization: Singapore University of Technology and Design
  innovation: A compact 1.1B model using the Llama 2 architecture and tokenizer, trained on about 3 trillion tokens, far more data than usual for its size.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: About 1 trillion tokens for up to 3 epochs (SlimPajama and StarCoder data)
  optimizer: AdamW
  tokenization: Llama 2 tokenizer
  number of parameters: 1.1B
  maximum number of parameters (in million): 1100
  hardware used: 16 NVIDIA A100-40G GPUs
  hardware information: Reached a training throughput of 24,000 tokens per second per A100-40G GPU.
  extension: TinyLlama v1.1
  application: Lightweight text generation and research
  has source code: https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Allen Institute for AI

- [OLMo](https://arxiv.org/abs/2402.00838)

  ```yaml
  Title: OLMo: Accelerating the Science of Language Models
  model family: OLMo
  date created: 2024-02-01
  organization: Allen Institute for AI
  innovation: A fully open release: weights together with the full training data (Dolma), training and evaluation code, training logs and hundreds of intermediate checkpoints, to support the scientific study of language models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: Dolma, an open pretraining corpus; all models trained on at least 2T tokens
  optimizer: AdamW
  tokenization: Modified GPT-NeoX-20B BPE tokenizer with extra tokens for masking personal information
  number of parameters: 1B, 7B
  maximum number of parameters (in million): 7000
  hardware used: NVIDIA A100 40GB GPUs and AMD GPUs (LUMI supercomputer)
  hardware information: Trained on two clusters to show the codebase runs on both NVIDIA and AMD hardware; the NVIDIA run used 27 nodes of 8 A100 40GB GPUs.
  application: Research on language models
  has source code: https://github.com/allenai/OLMo, https://huggingface.co/allenai/OLMo-7B
  blog post: https://allenai.org/olmo
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [OLMoE](https://arxiv.org/abs/2409.02060)

  ```yaml
  Title: OLMoE: Open Mixture-of-Experts Language Models
  model family: OLMo
  date created: 2024-09-03
  organization: Allen Institute for AI
  innovation: Fully open sparse Mixture-of-Experts model with 6.9B total and 1.3B active parameters, trained on 5.1T tokens, that outperforms models with similar active parameters and even larger ones such as Llama2-13B-Chat.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: 5.1 trillion tokens
  optimizer: AdamW
  number of parameters: 6.9B total, 1.3B active
  maximum number of parameters (in million): 6900
  hardware used: NVIDIA H100 GPUs
  extension: OLMoE-1B-7B-Instruct
  application: Research on Mixture-of-Experts models, chat
  has source code: https://huggingface.co/allenai/OLMoE-1B-7B-0924
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Molmo](https://arxiv.org/abs/2409.17146)

  ```yaml
  Title: Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models
  model family: Molmo
  date created: 2024-09-25
  organization: Allen Institute for AI
  innovation: Reached the level of closed vision language models using PixMo, a new set of human-collected captions, questions and pointing data gathered without outputs from other vision language models.
  pretraining architecture: Decoder with CLIP-based vision encoder; Mixture-of-Experts in MolmoE
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Supervised fine-tuning
  training corpus: PixMo datasets and open academic datasets
  optimizer: AdamW
  number of parameters: 1B activated (MolmoE), 7B, 72B
  maximum number of parameters (in million): 72000
  hardware used: NVIDIA H100 GPUs
  extension: MolmoE-1B, Molmo-7B-O, Molmo-7B-D, Molmo-72B
  application: Image understanding, pointing, counting, document questions
  has source code: https://github.com/allenai/molmo, https://huggingface.co/allenai/Molmo-72B-0924
  blog post: https://allenai.org/blog/molmo
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Tulu 3](https://arxiv.org/abs/2411.15124)

  ```yaml
  Title: Tulu 3: Pushing Frontiers in Open Language Model Post-Training
  model family: Tulu
  date created: 2024-11-22
  organization: Allen Institute for AI
  innovation: A fully open post-training recipe, with data, code, evaluation suite and models, that introduced Reinforcement Learning with Verifiable Rewards (RLVR), where the reward is whether an answer can be checked as correct.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of Llama 3.1)
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Reinforcement learning (RLVR)
  training corpus: 939,344 prompts for supervised fine-tuning and 425,145 for preference tuning
  number of parameters: 8B, 70B, 405B
  maximum number of parameters (in million): 405000
  hardware used: NVIDIA H100 GPUs
  hardware information: Supervised fine-tuning took 6 hours on 32 GPUs (8B) and 50 hours on 64 GPUs (70B).
  application: Chat, instruction following, mathematics, research on post-training
  has source code: https://github.com/allenai/open-instruct, https://huggingface.co/allenai/Llama-3.1-Tulu-3-70B
  license: Llama 3.1 Community License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [OLMo 2](https://arxiv.org/abs/2501.00656)

  ```yaml
  Title: 2 OLMo 2 Furious
  model family: OLMo
  date created: 2024-12-31
  organization: Allen Institute for AI
  innovation: Fully open 7B, 13B and 32B models with a more stable training recipe (reordered norm, QK-norm, z-loss) and a late-stage mid-training curriculum (Dolmino Mix 1124); weights, data, code and recipes are all released.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Reinforcement Learning with Verifiable Rewards
  training corpus: Up to 6T tokens: OLMo 2 Mix 1124 for pretraining and Dolmino Mix 1124 for mid-training
  optimizer: AdamW
  number of parameters: 7B, 13B, 32B
  maximum number of parameters (in million): 32000
  hardware used: Cluster of 1,024 NVIDIA H100 80GB GPUs
  extension: OLMo 2-Instruct
  application: Research on language models, chat
  has source code: https://github.com/allenai/OLMo-core, https://huggingface.co/allenai/OLMo-2-1124-13B
  blog post: https://allenai.org/blog/olmo2
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Olmo 3](https://arxiv.org/abs/2512.13961)

  ```yaml
  Title: Olmo 3
  model family: OLMo
  date created: 2025-12-15
  organization: Allen Institute for AI
  innovation: Fully open 7B and 32B models with released data, code and checkpoints for every stage, including Think variants for reasoning; Olmo 3 Base 32B is reported as the best fully open model at its size.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Reinforcement Learning with Verifiable Rewards
  training corpus: Up to 5.9T pretraining tokens, 100B midtraining tokens, and a long-context extension stage
  optimizer: AdamW
  tokenization: Same tokenizer as OLMo 2, derived from OpenAI cl100k
  number of parameters: 7B, 32B
  maximum number of parameters (in million): 32000
  hardware used: 1,024 NVIDIA H100 GPUs
  extension: Olmo 3 Think, Olmo 3 Instruct
  application: Reasoning, chat, research
  has source code: https://huggingface.co/allenai/Olmo-3-1125-32B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Olmo Hybrid](https://arxiv.org/abs/2604.03444)

  ```yaml
  Title: Olmo Hybrid: From Theory to Practice and Back
  model family: OLMo
  date created: 2026-04-03
  organization: Allen Institute for AI
  innovation: Replaces the sliding-window attention layers of Olmo 3 7B with Gated DeltaNet recurrent layers, and shows in a controlled comparison, with supporting theory, that the hybrid scales more efficiently than the pure transformer.
  pretraining architecture: Hybrid Gated DeltaNet and attention decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: Up to 6T tokens
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: NVIDIA B200 and H100 GPUs
  extension: Olmo Hybrid Instruct, Olmo Hybrid Think
  application: Text generation, research on hybrid architectures
  has source code: https://huggingface.co/allenai/Olmo-Hybrid-7B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Molmo 3](https://huggingface.co/allenai/Molmo3-8B)

  ```yaml
  Title: Molmo 3 (model card and blog post)
  model family: Molmo
  date created: 2026-12-03
  organization: Allen Institute for AI
  innovation: Brings 3D perception to an open vision language model: it estimates depth and surface direction, locates objects in 2D and 3D, and plans movements for robots.
  pretraining architecture: Decoder with SigLIP 2 vision encoder
  pretraining task: Causal language modeling over text, image and video (built on Qwen3)
  fine-tuning task: Supervised fine-tuning
  training corpus: Public third-party datasets and new Ai2 datasets
  number of parameters: 4B, 8B
  maximum number of parameters (in million): 8000
  extension: Molmo3-4B, Molmo3-8B
  application: Spatial reasoning, 3D grounding, segmentation, robotics
  has source code: https://huggingface.co/allenai/Molmo3-8B, https://huggingface.co/allenai/Molmo3-4B
  blog post: https://allenai.org/blog/molmo3
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Cohere

- [Aya 101](https://arxiv.org/abs/2402.07827)

  ```yaml
  Title: Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model
  model family: Aya
  date created: 2024-02-12
  organization: Cohere
  innovation: Follows instructions in 101 languages, more than half of them lower-resourced, doubling the language coverage of earlier open multilingual instruction models.
  pretraining architecture: Encoder-decoder
  pretraining task: Span corruption (pre-trained mT5)
  fine-tuning task: Instruction tuning
  training corpus: 203M instruction examples, including the Aya dataset and collection
  optimizer: Adafactor
  number of parameters: 13B
  maximum number of parameters (in million): 13000
  hardware used: TPUv4
  hardware information: Training used pod slices of up to 128 chips.
  application: Multilingual instruction following, translation, summarization
  has source code: https://huggingface.co/CohereLabs/aya-101
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Aya 23](https://arxiv.org/abs/2405.15032)

  ```yaml
  Title: Aya 23: Open Weight Releases to Further Multilingual Progress
  model family: Aya
  date created: 2024-05-23
  organization: Cohere
  innovation: Multilingual instruction-tuned models that pair a strong pre-trained Command model with the Aya collection, giving more depth on 23 languages instead of the breadth of 101 languages in Aya 101.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Multilingual instruction tuning on the Aya collection
  training corpus: Built on Cohere Command pre-trained models; fine-tuned on multilingual instruction data in 23 languages
  optimizer: Adam
  tokenization: BPE tokenizer with a vocabulary of 256K
  number of parameters: 8B, 35B
  maximum number of parameters (in million): 35000
  hardware used: TPU v4
  application: Multilingual chat and text generation in 23 languages
  has source code: https://huggingface.co/CohereLabs/aya-23-35B
  license: CC BY-NC 4.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Command A](https://arxiv.org/abs/2504.00698)

  ```yaml
  Title: Command A: An Enterprise-Ready Large Language Model
  model family: Command
  date created: 2025-04-01
  organization: Cohere
  innovation: Enterprise model optimised for agents, retrieval-augmented generation with grounding and tool use in 23 languages, built with a decentralised training approach that uses self-refinement and model merging.
  pretraining architecture: Decoder (hybrid attention)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, self-refinement, model merging
  number of parameters: 111B
  maximum number of parameters (in million): 111000
  extension: Command R7B
  application: Enterprise agents, retrieval-augmented generation, multilingual tasks
  has source code: https://huggingface.co/CohereLabs/c4ai-command-a-03-2025
  license: CC-BY-NC 4.0 (research use)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Tiny Aya](https://arxiv.org/abs/2603.11510)

  ```yaml
  Title: Tiny Aya: Bridging Scale and Multilingual Depth
  model family: Aya
  date created: 2026-03-12
  organization: Cohere
  innovation: A 3.35B model trained on 70 languages, with a globally balanced version and three versions specialised by region, aimed at even quality across languages rather than sheer scale.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Region-aware post-training, model merging
  training corpus: 6T tokens
  tokenization: Vocabulary of 262K
  number of parameters: 3.35B
  maximum number of parameters (in million): 3350
  hardware used: NVIDIA H100 GPUs
  hardware information: Pre-training used 256 GPUs; each post-training run finished within 24 hours on 16 GPUs.
  extension: Tiny Aya Global, Earth, Fire and Water
  application: Translation, multilingual text generation
  has source code: https://huggingface.co/CohereLabs/tiny-aya-global
  license: Creative Commons Attribution-NonCommercial 4.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Command A+](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16)

  ```yaml
  Title: Command A+ (model card)
  model family: Command
  date created: 2026-05-20
  organization: Cohere
  innovation: Cohere's open model for enterprise agents, a sparse Mixture-of-Experts trained without dropping tokens that takes images as input, covers 48 languages and, in its 4-bit version, runs on two H100 GPUs.
  pretraining architecture: Decoder, Mixture-of-Experts with interleaved sliding-window and global attention
  pretraining task: Causal language modeling over text and images
  number of parameters: 218B total, 25B activated
  maximum number of parameters (in million): 218000
  application: Enterprise agents, multilingual work, reasoning, image input
  has source code: https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16
  blog post: https://cohere.com/blog/command-a-plus
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [North Mini Code](https://huggingface.co/CohereLabs/North-Mini-Code-1.0)

  ```yaml
  Title: North Mini Code (model card and blog post)
  model family: North
  date created: 2026-06-09
  organization: Cohere
  innovation: Cohere's first agentic coding model, a small Mixture-of-Experts that alternates sliding-window attention with global attention that carries no positional embeddings.
  pretraining architecture: Decoder, sparse Mixture-of-Experts (128 experts, 8 activated)
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for tool use and agentic coding
  number of parameters: 30B total, 3B activated
  maximum number of parameters (in million): 30000
  application: Code generation, software engineering agents, terminal tasks
  has source code: https://huggingface.co/CohereLabs/North-Mini-Code-1.0
  blog post: https://cohere.com/blog/north-mini-code
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Stability AI

- [Stable LM 2 1.6B](https://arxiv.org/abs/2402.17834)

  ```yaml
  Title: Stable LM 2 1.6B Technical Report
  model family: StableLM
  date created: 2024-02-27
  organization: Stability AI
  innovation: A small multilingual model trained on about 2 trillion tokens of public data in seven languages, released with its full data mixture and training details; at publication it was the leading open model under 2B parameters.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: About 2 trillion tokens of public data in English, German, Spanish, French, Italian, Dutch and Portuguese
  optimizer: AdamW
  tokenization: Arcade100k BPE tokenizer
  number of parameters: 1.6B
  maximum number of parameters (in million): 1600
  hardware used: 512 NVIDIA A100 40GB GPUs (64 Amazon P4d instances)
  hardware information: Training required around 92k GPU hours.
  extension: Stable LM 2 Zephyr 1.6B
  application: Multilingual text generation and chat on small devices
  has source code: https://huggingface.co/stabilityai/stablelm-2-1_6b
  license: Open non-commercial license (Stability AI)
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Equall.ai

- [SaulLM-7B](https://arxiv.org/abs/2403.03883)

  ```yaml
  Title: SaulLM-7B: A pioneering Large Language Model for Law
  model family: Mistral
  date created: 2024-03-06
  organization: Equall.ai
  innovation: The first openly released model designed for legal text, combining continued pre-training on English legal documents with instruction tuning on legal datasets.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (continued pre-training of Mistral 7B)
  fine-tuning task: Instruction tuning on general and legal data
  training corpus: Over 30B tokens of English legal text
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  extension: SaulLM-7B-Instruct
  application: Legal text understanding and generation
  has source code: https://huggingface.co/Equall/Saul-7B-Instruct-v1
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### 01.AI

- [Yi](https://arxiv.org/abs/2403.04652)

  ```yaml
  Title: Yi: Open Foundation Models by 01.AI
  model family: Yi
  date created: 2024-03-07
  organization: 01.AI
  innovation: Bilingual English and Chinese models whose quality is attributed mainly to data engineering: a cascaded deduplication and quality-filtering pipeline for pretraining data and a small, carefully polished fine-tuning set; extended to 200K context and vision-language.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning
  training corpus: 3.1 trillion tokens of English and Chinese text
  optimizer: AdamW
  tokenization: BPE implemented in SentencePiece, 64,000-token vocabulary
  number of parameters: 6B, 34B
  maximum number of parameters (in million): 34000
  hardware used: NVIDIA A100 GPUs
  extension: Yi-Chat, Yi-VL (vision-language), 200K long-context models, depth-upscaled Yi-9B
  application: Bilingual chat, long-context understanding, vision-language tasks
  has source code: https://github.com/01-ai/Yi, https://huggingface.co/01-ai/Yi-34B
  blog post: https://www.01.ai/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### xAI

- [Grok-1](https://huggingface.co/xai-org/grok-1)

  ```yaml
  Title: Open Release of Grok-1 (blog post and model card)
  model family: Grok
  date created: 2024-03-17
  organization: xAI
  innovation: The raw base checkpoint of xAI's 314B Mixture-of-Experts model, trained from scratch and released with open weights and JAX example code; it is not fine-tuned for dialogue or any other application.
  pretraining architecture: Decoder, Mixture-of-Experts (8 experts, 2 used per token)
  pretraining task: Causal language modeling
  tokenization: SentencePiece, vocabulary of 131,072
  number of parameters: 314B
  maximum number of parameters (in million): 314000
  application: Text generation, base for further fine-tuning
  has source code: https://github.com/xai-org/grok-1, https://huggingface.co/xai-org/grok-1
  blog post: https://x.ai/news/grok-os
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Grok-2](https://huggingface.co/xai-org/grok-2)

  ```yaml
  Title: Grok 2 (model card)
  model family: Grok
  date created: 2024-08-13
  organization: xAI
  innovation: xAI's 2024 flagship, launched as a closed model and published with open weights a year later, in August 2025; unlike the Grok-1 release, this is a post-trained chat model.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for chat
  number of parameters: About 270B
  maximum number of parameters (in million): 270000
  application: Chat, reasoning, coding
  has source code: https://huggingface.co/xai-org/grok-2
  license: Grok 2 Community License Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Shanghai AI Laboratory

- [InternLM2](https://arxiv.org/abs/2403.17297)

  ```yaml
  Title: InternLM2 Technical Report
  model family: InternLM
  date created: 2024-03-26
  organization: Shanghai AI Laboratory
  innovation: Open models trained first on 4K and then 32K-token sequences, performing well on 200K-token Needle-in-a-Haystack tests, and aligned with supervised fine-tuning plus Conditional Online RLHF (COOL RLHF).
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Conditional Online RLHF (COOL RLHF)
  training corpus: Diverse text, code and long-context data
  optimizer: AdamW
  number of parameters: 1.8B, 7B, 20B
  maximum number of parameters (in million): 20000
  extension: InternLM2-Chat
  application: Chat, long-context understanding, tool use
  has source code: https://huggingface.co/internlm/internlm2-20b
  license: Apache 2.0 (code); weights free for research and, on application, commercial use
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Intern-S1](https://arxiv.org/abs/2508.15763)

  ```yaml
  Title: Intern-S1: A Scientific Multimodal Foundation Model
  model family: InternLM
  date created: 2025-08-21
  organization: Shanghai AI Laboratory
  innovation: A scientific multimodal Mixture-of-Experts model built on Qwen3-235B with dedicated encoders and a dynamic tokenizer for scientific data such as molecules and time series, trained with reinforcement learning over more than 1000 tasks.
  pretraining architecture: Decoder, Mixture-of-Experts, with vision and time-series encoders
  pretraining task: Causal language modeling (continued pre-training)
  fine-tuning task: Supervised fine-tuning, Mixture-of-Rewards reinforcement learning
  training corpus: 5T tokens of continued pre-training, including over 2.5T tokens from scientific domains
  optimizer: AdamW
  tokenization: Dynamic tokenizer for scientific sequences such as molecules and proteins
  number of parameters: 241B total, 28B activated (Intern-S1-mini 8B)
  maximum number of parameters (in million): 241000
  extension: Intern-S1-mini
  application: Scientific reasoning in chemistry, materials, biology and earth science
  has source code: https://github.com/InternLM/Intern-S1, https://huggingface.co/internlm/Intern-S1
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Intern-S2-Preview](https://arxiv.org/abs/2608.13505)

  ```yaml
  Title: Intern-S2-Preview: Scientific Agentic Foundation Model
  model family: Intern-S
  date created: 2026-08-13
  organization: Shanghai AI Laboratory
  innovation: Scientific models that learn directly from rendered pages of scientific documents and extend time series modelling from understanding signals to forecasting them, trained for long agentic research tasks.
  pretraining architecture: Decoder, Mixture-of-Experts with vision encoder and time series modules
  pretraining task: Causal language modeling over text, images and time series
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, on-policy distillation
  number of parameters: 35B, 397B
  maximum number of parameters (in million): 397000
  extension: Intern-S2-397B
  application: Scientific reasoning, multimodal understanding, forecasting, agent tasks
  has source code: https://github.com/InternLM/Intern-S1, https://huggingface.co/internlm/Intern-S2-Preview-397B, https://huggingface.co/internlm/Intern-S2-Preview
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### RWKV Project

- [RWKV Eagle and Finch](https://arxiv.org/abs/2404.05892)

  ```yaml
  Title: Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence
  model family: RWKV
  date created: 2024-04-08
  organization: RWKV Project
  innovation: RNN-based architectures improving on RWKV-4: Eagle (RWKV-5) adds multi-headed matrix-valued states and Finch (RWKV-6) adds dynamic recurrence, keeping RNN inference efficiency while competing with Transformers.
  pretraining architecture: Recurrent neural network (RWKV)
  pretraining task: Causal language modeling
  training corpus: RWKV World v2, a 1.12 trillion-token multilingual corpus
  optimizer: Adam
  tokenization: RWKV World Tokenizer (greedy matching)
  number of parameters: Eagle: 0.46B to 7.5B; Finch: 1.6B, 3.1B
  maximum number of parameters (in million): 7500
  application: Multilingual text generation with constant-memory inference
  has source code: https://huggingface.co/RWKV/v6-Finch-7B-HF
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Tsinghua University, and ModelBest

- [MiniCPM](https://arxiv.org/abs/2404.06395)

  ```yaml
  Title: MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies
  model family: MiniCPM
  date created: 2024-04-09
  organization: Tsinghua University, ModelBest
  innovation: Small models (1.2B and 2.4B non-embedding parameters) that perform on par with 7B to 13B models, using model wind-tunnel experiments for scaling and the Warmup-Stable-Decay (WSD) learning rate scheduler.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  number of parameters: 1.2B, 2.4B (non-embedding)
  maximum number of parameters (in million): 2400
  extension: MiniCPM-DPO, MiniCPM-MoE, MiniCPM-128K
  application: On-device language models
  has source code: https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16
  license: Apache 2.0 (code), MiniCPM Model License (weights)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiniCPM4](https://arxiv.org/abs/2506.07900)

  ```yaml
  Title: MiniCPM4: Ultra-Efficient LLMs on End Devices
  model family: MiniCPM
  date created: 2025-06-09
  organization: Tsinghua University, ModelBest
  innovation: Tunes architecture, data, training and inference together for end devices, with trainable sparse attention (InfLLM v2), strictly filtered data and a dedicated inference framework (CPM.cu) that adds speculative decoding.
  pretraining architecture: Decoder with trainable sparse attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (modified GRPO)
  training corpus: 8.3T tokens (8B model)
  number of parameters: 0.5B, 8B
  maximum number of parameters (in million): 8000
  extension: MiniCPM4.1, BitCPM4
  application: On-device assistants, long-text processing, tool use
  has source code: https://github.com/OpenBMB/MiniCPM, https://huggingface.co/openbmb/MiniCPM4-8B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)

  ```yaml
  Title: MiniCPM5-15B-A2.5B (model card)
  model family: MiniCPM
  date created: 2026-12-03
  organization: Tsinghua University, ModelBest
  innovation: A sparse model for on-device agents, trained so that upcoming experts can be predicted and prefetched, which lets it run on a phone in about 3 GB of memory.
  pretraining architecture: Decoder, sparse Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, on-policy distillation from 22 teachers
  training corpus: Ultra-FineWeb, UltraData and other data
  tokenization: Vocabulary of 130,560
  number of parameters: 15B total, 2.5B activated
  maximum number of parameters (in million): 15000
  extension: MiniCPM5-1B, MiniCPM5-2B
  application: On-device agents, coding, tool use, mathematics
  has source code: https://github.com/OpenBMB/MiniCPM, https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Apple

- [OpenELM](https://arxiv.org/abs/2404.14619)

  ```yaml
  Title: OpenELM: An Efficient Language Model Family with Open Training and Inference Framework
  model family: OpenELM
  date created: 2024-04-22
  organization: Apple
  innovation: Uses layer-wise scaling to give each transformer layer a different number of heads and feed-forward width; released with the full training and evaluation framework, logs and checkpoints, and beats OLMo by 2.36% at about 1B parameters while needing fewer pre-training tokens.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning, parameter-efficient fine-tuning (LoRA, DoRA)
  training corpus: About 1.8 trillion tokens of public data, including subsets of RedPajama and Dolma v1.6
  optimizer: AdamW
  tokenization: Same tokenizer as LLaMA
  number of parameters: 270M, 450M, 1.1B, 3B
  maximum number of parameters (in million): 3000
  hardware used: 128 NVIDIA A100 or H100 80GB GPUs
  hardware information: Pre-training took 3 to 13 days depending on model size.
  extension: OpenELM-Instruct
  application: On-device text generation, research
  has source code: https://github.com/apple/corenet, https://huggingface.co/apple/OpenELM-3B
  license: Apple Sample Code License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Apple Foundation Model (AFM)](https://arxiv.org/abs/2407.21075)

  ```yaml
  Title: Apple Intelligence Foundation Language Models
  model family: AFM
  date created: 2024-07-29
  organization: Apple
  innovation: Foundation models behind Apple Intelligence: a roughly 3B on-device model, obtained with knowledge distillation and structural pruning, and a larger server model for Private Cloud Compute.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Knowledge distillation (on-device model)
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: Licensed publisher data, curated public and open-source datasets and publicly available web data; AFM-server trained on 6.3T tokens
  tokenization: BPE (SentencePiece), numbers split into individual digits
  number of parameters: AFM-on-device: about 3B (AFM-server not disclosed)
  hardware used: TPUv4
  hardware information: AFM-server was trained from scratch on 8192 TPUv4 chips.
  extension: AFM-on-device, AFM-server
  application: Apple Intelligence features on device and in Private Cloud Compute
  license: Closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### IBM

- [Granite Code](https://arxiv.org/abs/2405.04324)

  ```yaml
  Title: Granite Code Models: A Family of Open Foundation Models for Code Intelligence
  model family: Granite
  date created: 2024-05-07
  organization: IBM
  innovation: Decoder-only code models trained in two phases, first on code in 116 programming languages and then on a mix of high-quality code and natural language, released under Apache 2.0 for enterprise software development.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, Fill-in-the-middle
  fine-tuning task: Instruction tuning (Granite Code Instruct)
  training corpus: 3 to 4 trillion tokens of code in 116 programming languages, then 500 billion tokens of code and natural language
  optimizer: AdamW
  tokenization: BPE, same tokenizer as StarCoder
  number of parameters: 3B, 8B, 20B, 34B
  maximum number of parameters (in million): 34000
  hardware used: NVIDIA A100 and H100 GPUs (IBM Vela and Blue Vela clusters)
  extension: Granite Code Instruct
  application: Code generation, fixing, explanation, translation and application modernization
  has source code: https://github.com/ibm-granite/granite-code-models, https://huggingface.co/ibm-granite/granite-34b-code-base-8k
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Granite 4.0](https://huggingface.co/ibm-granite/granite-4.0-h-small)

  ```yaml
  Title: Granite 4.0 (model cards)
  model family: Granite
  date created: 2025-10-02
  organization: IBM
  innovation: Moves IBM's enterprise models to a hybrid of Mamba-2 and transformer layers, which lowers memory use for long inputs and many parallel sessions.
  pretraining architecture: Hybrid decoder (Mamba-2 and grouped-query attention), Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, model merging
  training corpus: Permissively licensed instruction data and internal synthetic data (fine-tuning)
  number of parameters: 32B (H-Small)
  maximum number of parameters (in million): 32000
  hardware used: NVIDIA GB200 NVL72 cluster
  extension: Granite 4.0 H-Small, H-Tiny, H-Micro and Micro
  application: Retrieval-augmented generation, tool calling, enterprise assistants
  has source code: https://github.com/ibm-granite/granite-4.0-language-models, https://huggingface.co/ibm-granite/granite-4.0-h-small
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

- [Granite 4.2](https://huggingface.co/ibm-granite/granite-4.2-30b)

  ```yaml
  Title: Granite 4.2 (model card)
  model family: Granite
  date created: 2026-08-25
  organization: IBM
  innovation: Adds built-in reasoning to IBM's open enterprise models, with full, low-effort and non-thinking modes, by further training the dense Granite 4.1 base models.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO and RLHF)
  training corpus: Granite 4.1 base models, pre-trained on about 15 trillion tokens
  number of parameters: 3B, 8B, 30B
  maximum number of parameters (in million): 30000
  hardware used: NVIDIA GB200 NVL72 cluster (CoreWeave)
  application: Reasoning, code generation, tool calling, agents, multilingual dialogue
  has source code: https://github.com/ibm-granite/granite-4.2-language-models, https://huggingface.co/ibm-granite/granite-4.2-30b
  blog post: https://huggingface.co/blog/ibm-granite/granite-4-2
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Zyphra

- [Zamba](https://arxiv.org/abs/2405.16712)

  ```yaml
  Title: Zamba: A Compact 7B SSM Hybrid Model
  model family: Zamba
  date created: 2024-05-26
  organization: Zyphra
  innovation: A hybrid of a Mamba backbone with a single shared attention block applied every few layers, which gives attention-like quality with far fewer parameters and less memory at inference.
  pretraining architecture: Hybrid state space model (Mamba) with shared attention
  pretraining task: Causal language modeling
  training corpus: 1T tokens of open web datasets, followed by an annealing phase on high-quality data
  tokenization: Mistral tokenizer
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  hardware used: 128 NVIDIA H100 GPUs
  hardware information: Trained for about 30 days.
  application: Text generation, efficient inference
  has source code: https://huggingface.co/Zyphra/Zamba-7B-v1
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), state space model
  ```

- [ZAYA1-8B](https://arxiv.org/abs/2605.05365)

  ```yaml
  Title: ZAYA1-8B Technical Report
  model family: ZAYA
  date created: 2026-05-06
  organization: Zyphra
  innovation: A reasoning model with only 700M active parameters, pre-trained, mid-trained and fine-tuned entirely on AMD hardware; its Markovian RSA method aggregates parallel reasoning traces at test time while carrying forward only a short tail.
  pretraining architecture: Decoder, Mixture-of-Experts (MoE++)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, four-stage Reinforcement learning
  training corpus: 12T tokens of base pre-training and 1.2T tokens of reasoning-focused mid-training
  optimizer: Muon
  tokenization: Gemma 3 tokenizer, vocabulary of 262,272
  number of parameters: 8B total, 700M activated
  maximum number of parameters (in million): 8000
  hardware used: AMD MI300X GPUs with AMD Pensando Pollara networking
  application: Mathematical reasoning, coding
  has source code: https://huggingface.co/Zyphra/ZAYA1-8B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Zhipu AI

- [GLM-4](https://arxiv.org/abs/2406.12793)

  ```yaml
  Title: ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools
  model family: GLM
  date created: 2024-06-18
  organization: Zhipu AI
  innovation: Reviews the ChatGLM family from GLM-130B to GLM-4; GLM-4 is pre-trained on ten trillion tokens and the GLM-4 All Tools version decides on its own when to use a web browser, Python interpreter or text-to-image model.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: About ten trillion tokens, mostly Chinese and English with a small share from 24 other languages
  tokenization: cl100k_base tokens merged with Chinese and multilingual tokens, vocabulary of 150,000
  number of parameters: GLM-4-9B (larger GLM-4 sizes not disclosed)
  maximum number of parameters (in million): 9000
  extension: GLM-4-Air, GLM-4-9B, GLM-4 All Tools
  application: Chat, long-context tasks, tool use
  has source code: https://huggingface.co/THUDM/glm-4-9b
  license: GLM-4 License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-4.1V-Thinking and GLM-4.5V](https://arxiv.org/abs/2507.01006)

  ```yaml
  Title: GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
  model family: GLM
  date created: 2025-07-01
  organization: Zhipu AI
  innovation: Vision language models built around reasoning, trained with Reinforcement Learning with Curriculum Sampling (RLCS), which keeps choosing tasks of suitable difficulty as the model improves.
  pretraining architecture: Decoder with vision encoder (Mixture-of-Experts in GLM-4.5V)
  pretraining task: Causal language modeling over text, image and video
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO with curriculum sampling)
  number of parameters: 9B (GLM-4.1V-Thinking), 106B (12B activated, GLM-4.5V)
  maximum number of parameters (in million): 106000
  extension: GLM-4.6V
  application: Image and video reasoning, document parsing, visual grounding, GUI agents, coding
  has source code: https://github.com/zai-org/GLM-V, https://huggingface.co/zai-org/GLM-4.5V, https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-4.5](https://arxiv.org/abs/2508.06471)

  ```yaml
  Title: GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models
  model family: GLM
  date created: 2025-08-08
  organization: Zhipu AI
  innovation: Mixture-of-Experts model with a hybrid reasoning method that supports both thinking and direct-response modes, built for agentic, reasoning and coding tasks through multi-stage training and expert-model iteration with reinforcement learning.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, expert model iteration, Reinforcement learning
  training corpus: 23T tokens (multi-stage training)
  optimizer: Muon
  number of parameters: 355B total, 32B activated (GLM-4.5-Air: 106B total)
  maximum number of parameters (in million): 355000
  extension: GLM-4.5-Air
  application: Agents, reasoning, coding
  has source code: https://github.com/zai-org/GLM-4.5, https://huggingface.co/zai-org/GLM-4.5
  blog post: https://z.ai/blog/glm-4.5
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-4.6](https://huggingface.co/zai-org/GLM-4.6)

  ```yaml
  Title: GLM-4.6 (model card)
  model family: GLM
  date created: 2025-09-30
  organization: Zhipu AI
  innovation: Extends GLM-4.5 to a 200K-token context, with stronger coding, tool use during reasoning and more natural writing.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for reasoning, coding and agents
  number of parameters: 357B
  maximum number of parameters (in million): 357000
  application: Agentic coding, search agents, writing
  has source code: https://github.com/zai-org/GLM-4.5, https://huggingface.co/zai-org/GLM-4.6
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-4.7](https://huggingface.co/zai-org/GLM-4.7)

  ```yaml
  Title: GLM-4.7 (model card)
  model family: GLM
  date created: 2025-12-22
  organization: Zhipu AI
  innovation: Improves on GLM-4.6 in multilingual and terminal-based coding, tool use and interface design, and reasons between actions while preserving its thinking across turns.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for reasoning, coding and agents
  number of parameters: 358B
  maximum number of parameters (in million): 358000
  extension: GLM-4.7-Flash
  application: Agentic coding, web design, tool use, reasoning
  has source code: https://github.com/zai-org/GLM-4.5, https://huggingface.co/zai-org/GLM-4.7
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-5](https://arxiv.org/abs/2602.15763)

  ```yaml
  Title: GLM-5: from Vibe Coding to Agentic Engineering
  model family: GLM
  date created: 2026-02-17
  organization: Zhipu AI
  innovation: Doubles GLM-4.5 to 744B parameters (40B active), adopts DeepSeek Sparse Attention (DSA) to reduce long-context cost, and adds an asynchronous reinforcement learning infrastructure aimed at agentic software engineering.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Reinforcement learning (asynchronous)
  training corpus: 28.5 trillion tokens; mid-training extends context from 4K to 200K
  optimizer: Muon
  number of parameters: 744B total, 40B active
  maximum number of parameters (in million): 744000
  application: Agentic coding and software engineering
  has source code: https://github.com/zai-org/GLM-5, https://huggingface.co/zai-org/GLM-5
  blog post: https://z.ai/blog/glm-5
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2)

  ```yaml
  Title: GLM-5.2 (model card)
  model family: GLM
  date created: 2026-06-16
  organization: Zhipu AI
  innovation: Makes a 1M-token context usable for long tasks by reusing one sparse-attention index across every four layers, which cuts computation per token by 2.9 times at full length.
  pretraining architecture: Decoder, Mixture-of-Experts with sparse attention
  pretraining task: Causal language modeling, multi-token prediction
  fine-tuning task: Post-training for coding and long-horizon agents
  number of parameters: 753B
  maximum number of parameters (in million): 753000
  application: Long-horizon coding, agents, reasoning
  has source code: https://github.com/zai-org/GLM-5, https://huggingface.co/zai-org/GLM-5.2
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)

  ```yaml
  Title: GLM-5.3 (model card)
  model family: GLM
  date created: 2026-08-14
  organization: Zhipu AI
  innovation: Keeps the base model of GLM-5.2 and improves only through post-training, with large gains in coding, long-horizon tasks and cybersecurity; the weights followed about two weeks after launch, after a safety evaluation.
  pretraining architecture: Decoder, Mixture-of-Experts with sparse attention
  pretraining task: Causal language modeling
  fine-tuning task: Extended post-training on the GLM-5.2 base
  number of parameters: About 743B total
  maximum number of parameters (in million): 743000
  extension: GLM-5.3-Flash
  application: Coding, long-horizon agents, cybersecurity
  has source code: https://huggingface.co/zai-org/GLM-5.3
  license: GLM-5.3 License (GLM-5.3-Flash is MIT)
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### LG AI Research

- [EXAONE 3.0](https://arxiv.org/abs/2408.03541)

  ```yaml
  Title: EXAONE 3.0 7.8B Instruction Tuned Language Model
  model family: EXAONE
  date created: 2024-08-07
  organization: LG AI Research
  innovation: LG AI Research's first open model: a bilingual Korean and English model with a tokenizer designed for Korean, trained on 8T tokens, with strong instruction following and Korean results.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning
  training corpus: 8T tokens
  tokenization: Byte-level BPE, vocabulary of 102,400
  number of parameters: 7.8B
  maximum number of parameters (in million): 7800
  hardware used: NVIDIA H100 GPUs (Google Cloud Platform)
  application: Korean and English chat and text generation
  has source code: https://huggingface.co/LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct
  license: EXAONE AI Model License (non-commercial)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [EXAONE 4.0](https://arxiv.org/abs/2507.11407)

  ```yaml
  Title: EXAONE 4.0: Unified Large Language Models Integrating Non-reasoning and Reasoning Modes
  model family: EXAONE
  date created: 2025-07-15
  organization: LG AI Research
  innovation: Combines a non-reasoning mode and a reasoning mode in one model, adds agentic tool use, and extends language support to Spanish alongside English and Korean.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  training corpus: 14 trillion tokens for the 32B model
  tokenization: Same tokenizer and vocabulary as EXAONE 3.5
  number of parameters: 1.2B, 32B
  maximum number of parameters (in million): 32000
  application: Reasoning, agentic tool use, Korean, English and Spanish tasks
  has source code: https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B
  license: EXAONE AI Model License (research use)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [K-EXAONE](https://arxiv.org/abs/2601.01739)

  ```yaml
  Title: K-EXAONE Technical Report
  model family: EXAONE
  date created: 2026-01-05
  organization: LG AI Research
  innovation: LG AI Research's first large Mixture-of-Experts model, built under a Korean government programme, with hybrid attention, a 256K-token context and coverage of six languages.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, preference learning
  optimizer: Muon
  tokenization: Vocabulary of 150K, covering Korean, English, Spanish, German, Japanese and Vietnamese
  number of parameters: 236B total, 23B activated
  maximum number of parameters (in million): 236000
  application: Multilingual chat, reasoning, agentic tool use
  has source code: https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B
  license: K-EXAONE AI Model License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [EXAONE 4.5](https://arxiv.org/abs/2604.08644)

  ```yaml
  Title: EXAONE 4.5 Technical Report
  model family: EXAONE
  date created: 2026-04-09
  organization: LG AI Research
  innovation: LG AI Research's first open-weight vision language model, adding a billion-parameter-scale vision encoder to EXAONE 4.0 and focusing its training data on documents.
  pretraining architecture: Decoder with vision encoder
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Supervised fine-tuning, preference optimization (DPO, GROUPER), Reinforcement learning
  training corpus: Text and image data, with an emphasis on document-centric corpora
  number of parameters: 33B
  maximum number of parameters (in million): 33000
  application: Document understanding, Korean and multilingual reasoning, long context (256K tokens)
  has source code: https://github.com/LG-AI-EXAONE/EXAONE-4.5, https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B
  license: EXAONE AI Model License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [K-EXAONE 2.0](https://arxiv.org/abs/2608.04505)

  ```yaml
  Title: K-EXAONE 2.0 Technical Report
  model family: EXAONE
  date created: 2026-08-05
  organization: LG AI Research
  innovation: Grows K-EXAONE to more than three times its size by expanding the existing model rather than training from scratch, and widens language coverage from six to ten.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid attention
  pretraining task: Causal language modeling (continued pre-training of K-EXAONE)
  fine-tuning task: Mid-training, online Reinforcement learning (AGAPO), preference optimization (GrouPER)
  training corpus: 8T additional tokens after the model expansion
  tokenization: K-EXAONE tokenizer
  number of parameters: 750B total, 37B activated
  maximum number of parameters (in million): 750000
  application: Agentic coding, long-context retrieval, multilingual and Korean tasks
  has source code: https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Nous Research

- [Hermes 3](https://arxiv.org/abs/2408.11857)

  ```yaml
  Title: Hermes 3 Technical Report
  model family: Hermes
  date created: 2024-08-15
  organization: Nous Research
  innovation: A neutrally aligned generalist that follows system prompts closely for role-play, tool use and reasoning, offered in sizes up to a full fine-tune of Llama 3.1 405B.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of Llama 3.1)
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  optimizer: AdamW
  number of parameters: 8B, 70B, 405B
  maximum number of parameters (in million): 405000
  hardware used: NVIDIA H100 GPUs
  hardware information: The 405B model used 128 GPUs for 2,086 GPU hours.
  application: Chat, role-play, tool use, agents
  has source code: https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-405B
  license: Llama 3 Community License Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Hermes 4](https://arxiv.org/abs/2508.18255)

  ```yaml
  Title: Hermes 4 Technical Report
  model family: Hermes
  date created: 2025-08-25
  organization: Nous Research
  innovation: Open-weight hybrid reasoning models that combine structured multi-turn reasoning with broad instruction following, trained on a much larger synthesised post-training corpus and tuned to be steerable with few refusals.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of Llama 3.1 and Qwen3 14B)
  fine-tuning task: Post-training on reasoning and non-reasoning data
  training corpus: About 5 million post-training samples
  number of parameters: 14B, 70B, 405B
  maximum number of parameters (in million): 405000
  application: Chat, reasoning, coding, structured outputs, creative writing
  has source code: https://huggingface.co/NousResearch/Hermes-4-405B, https://huggingface.co/NousResearch/Hermes-4-14B
  license: Llama 3 license (70B and 405B), Apache 2.0 (14B)
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Tencent

- [Hunyuan-Large](https://arxiv.org/abs/2411.02265)

  ```yaml
  Title: Hunyuan-Large: An Open-Source MoE Model with 52 Billion Activated Parameters by Tencent
  model family: Hunyuan
  date created: 2024-11-04
  organization: Tencent
  innovation: At release, the largest open Transformer-based Mixture-of-Experts model, with 389B total parameters and contexts up to 256K tokens; uses large-scale synthetic data, KV-cache compression and expert-specific learning rates.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement Learning from Human Feedback
  training corpus: 7T tokens, including nearly 1.5T tokens of synthetic data
  optimizer: AdamW
  number of parameters: 389B total, 52B activated
  maximum number of parameters (in million): 389000
  extension: Hunyuan-Large-Instruct
  application: Chat, long-context tasks, mathematics, code
  has source code: https://huggingface.co/tencent/Tencent-Hunyuan-Large
  license: Tencent Hunyuan License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431)

  ```yaml
  Title: Hunyuan-TurboS: Advancing Large Language Models through Mamba-Transformer Synergy and Adaptive Chain-of-Thought
  model family: Hunyuan
  date created: 2025-05-21
  organization: Tencent
  innovation: A large hybrid Transformer-Mamba2 Mixture-of-Experts model, the first industry-deployed large Mamba model according to its authors, that adapts whether to answer quickly or reason step by step.
  pretraining architecture: Hybrid Mamba2-Transformer decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, adaptive long and short chain-of-thought fusion, Reinforcement learning
  training corpus: 16T tokens
  optimizer: AdamW
  tokenization: Hunyuan-Large tokenizer
  number of parameters: 560B total, 56B activated
  maximum number of parameters (in million): 560000
  application: Chat, reasoning, long-context understanding (256K tokens)
  license: Closed source, available through API (Tencent Cloud)
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

- [Hunyuan-A13B](https://arxiv.org/abs/2609.27284)

  ```yaml
  Title: Hunyuan-A13B Technical Report
  model family: Hunyuan
  date created: 2025-06-27
  organization: Tencent
  innovation: An open Mixture-of-Experts model that activates only 13B of its 80B parameters and offers two reasoning modes, fast thinking for routine queries and slow thinking for complex multi-step problems.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  training corpus: More than 20T tokens, with extra curation of STEM data
  tokenization: Hunyuan-Large tokenizer, vocabulary of 128K
  number of parameters: 80B total, 13B activated
  maximum number of parameters (in million): 80000
  extension: Hunyuan-A13B-Instruct
  application: Mathematics, science, programming, agent tasks
  has source code: https://github.com/Tencent-Hunyuan/Hunyuan-A13B, https://huggingface.co/tencent/Hunyuan-A13B-Instruct
  license: Tencent Hunyuan A13B License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Hy4](https://huggingface.co/tencent/Hy4)

  ```yaml
  Title: Hy4 (model card)
  model family: Hunyuan
  date created: 2026-11-04
  organization: Tencent
  innovation: Combines gated sparse attention that reuses its index across layers with identity hyper-connections, supporting a 1M-token context, image input and a built-in drafter for speculative decoding.
  pretraining architecture: Decoder, Mixture-of-Experts with Gated DeepSeek Sparse Attention and vision encoder
  pretraining task: Causal language modeling over text and images
  fine-tuning task: Post-training for agent and professional tasks
  tokenization: Vocabulary of 120,832
  number of parameters: 770B total, 49B activated
  maximum number of parameters (in million): 770000
  extension: Hy4 preview, Hy4 base
  application: Computer use, game and front-end development, finance, scientific research
  has source code: https://huggingface.co/tencent/Hy4, https://huggingface.co/tencent/Hy4-base
  license: Tencent Hy License
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### MiniMax

- [MiniMax-01](https://arxiv.org/abs/2501.08313)

  ```yaml
  Title: MiniMax-01: Scaling Foundation Models with Lightning Attention
  model family: MiniMax
  date created: 2025-01-14
  organization: MiniMax
  innovation: Combines lightning attention (an efficient linear attention) with Mixture-of-Experts to handle very long inputs: trained with up to 1 million tokens of context and able to extrapolate to 4 million at inference.
  pretraining architecture: Decoder (hybrid lightning and softmax attention, Mixture-of-Experts)
  pretraining task: Causal language modeling
  tokenization: BPE
  number of parameters: 456B total, 45.9B activated
  maximum number of parameters (in million): 456000
  hardware used: NVIDIA H20 GPUs
  hardware information: Optimised to reach over 75% model FLOPs utilisation end-to-end on the NVIDIA H20.
  extension: MiniMax-Text-01, MiniMax-VL-01
  application: Long-context text and vision-language tasks
  has source code: https://huggingface.co/MiniMaxAI/MiniMax-Text-01
  license: MiniMax Model Agreement
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiniMax-M1](https://arxiv.org/abs/2506.13585)

  ```yaml
  Title: MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention
  model family: MiniMax
  date created: 2025-06-16
  organization: MiniMax
  innovation: An open hybrid-attention reasoning model built on MiniMax-Text-01 with a native 1M-token context; lightning attention makes long reasoning cheap, and the new CISPO reinforcement-learning algorithm clips importance-sampling weights instead of token updates.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid lightning and softmax attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (CISPO)
  training corpus: 7.5T tokens of reasoning-intensive continued pre-training on top of MiniMax-Text-01
  optimizer: AdamW
  number of parameters: 456B total, 45.9B activated
  maximum number of parameters (in million): 456000
  hardware used: 512 NVIDIA H800 GPUs
  hardware information: The full reinforcement-learning run took three weeks, about 534,700 USD in rented compute.
  extension: MiniMax-M1-40k, MiniMax-M1-80k
  application: Long-context reasoning, software engineering, agentic tool use
  has source code: https://github.com/MiniMax-AI/MiniMax-M1, https://huggingface.co/MiniMaxAI/MiniMax-M1-80k
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2)

  ```yaml
  Title: MiniMax-M2 (model card)
  model family: MiniMax
  date created: 2025-10-27
  organization: MiniMax
  innovation: A compact Mixture-of-Experts model for coding and agent workflows that keeps only 10B parameters active, trading size for lower latency and cost over long tool chains.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for coding and agent tasks
  number of parameters: 230B total, 10B activated
  maximum number of parameters (in million): 230000
  extension: MiniMax-M2.1, MiniMax-M2.5, MiniMax-M2.7
  application: Coding, agents, tool use
  has source code: https://github.com/MiniMax-AI/MiniMax-M2, https://huggingface.co/MiniMaxAI/MiniMax-M2
  license: Modified MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3)

  ```yaml
  Title: MiniMax-M3 (model card)
  model family: MiniMax
  date created: 2026-06-01
  organization: MiniMax
  innovation: A natively multimodal model with a 1M-token context based on MiniMax Sparse Attention (MSA, described in arXiv 2606.13392), which cuts per-token compute at 1M context to 1/20 of MiniMax-M2.
  pretraining architecture: Decoder, Mixture-of-Experts with MiniMax Sparse Attention
  pretraining task: Causal language modeling over text, image and video
  number of parameters: About 428B total, 23B activated
  maximum number of parameters (in million): 428000
  extension: MiniMax-M3.1-Flash
  application: Coding, long-horizon agents, office work, multimodal understanding
  has source code: https://github.com/MiniMax-AI/MSA, https://huggingface.co/MiniMaxAI/MiniMax-M3
  blog post: https://minimax.io/blog/minimax-m3
  license: MiniMax Community License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)

  ```yaml
  Title: MiniMax-M3.1-Flash (model card)
  model family: MiniMax
  date created: 2026-10-19
  organization: MiniMax
  innovation: Uses sparse attention in every layer, together with quantization-aware training and a built-in draft head, to make a multimodal agent model with a 1M-token context cheaper to run.
  pretraining architecture: Decoder, Mixture-of-Experts with MiniMax Sparse Attention
  pretraining task: Causal language modeling over text, image and video
  fine-tuning task: Post-training for agent tasks, quantization-aware training
  number of parameters: About 428B total, 23B activated
  maximum number of parameters (in million): 428000
  application: Coding, agents, computer use, cybersecurity
  has source code: https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash
  license: MiniMax Community License
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Moonshot AI

- [Kimi k1.5](https://arxiv.org/abs/2501.12599)

  ```yaml
  Title: Kimi k1.5: Scaling Reinforcement Learning with LLMs
  model family: Kimi
  date created: 2025-01-22
  organization: Moonshot AI
  innovation: Multimodal model trained with reinforcement learning using long-context scaling (RL context up to 128K) and improved policy optimisation, without Monte Carlo tree search, value functions or process reward models.
  fine-tuning task: Reinforcement learning with long-context scaling
  application: Multimodal reasoning, mathematics, coding
  license: Closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Moonlight](https://arxiv.org/abs/2502.16982)

  ```yaml
  Title: Muon is Scalable for LLM Training
  model family: Moonlight
  date created: 2025-02-24
  organization: Moonshot AI
  innovation: Shows that the Muon optimizer scales to large models once weight decay and per-parameter update scaling are added, reaching better performance than comparable models with far fewer training FLOPs.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning
  training corpus: 5.7T tokens
  optimizer: Muon
  number of parameters: 16B total, 3B activated
  maximum number of parameters (in million): 16000
  extension: Moonlight-16B-A3B-Instruct
  application: Text generation, research on training efficiency
  has source code: https://github.com/MoonshotAI/Moonlight, https://huggingface.co/moonshotai/Moonlight-16B-A3B
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi-VL](https://arxiv.org/abs/2504.07491)

  ```yaml
  Title: Kimi-VL Technical Report
  model family: Kimi
  date created: 2025-04-10
  organization: Moonshot AI
  innovation: An efficient vision language model that activates only 2.8B parameters in its language decoder, reads images at native resolution through the MoonViT encoder and handles a 128K-token context.
  pretraining architecture: Decoder, Mixture-of-Experts with vision encoder
  pretraining task: Causal language modeling over text, image and video
  fine-tuning task: Supervised fine-tuning, long chain-of-thought fine-tuning and Reinforcement learning (Thinking variant)
  training corpus: 5.2T text tokens (Moonlight checkpoint), then 4.4T tokens of further training
  optimizer: Muon
  number of parameters: 16B total, 2.8B activated, plus a 400M vision encoder
  maximum number of parameters (in million): 16000
  extension: Kimi-VL-Thinking, Kimi-VL-Thinking-2506
  application: Multimodal reasoning, OCR, long video and document understanding, computer-use agents
  has source code: https://github.com/MoonshotAI/Kimi-VL, https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi-Audio](https://arxiv.org/abs/2504.18425)

  ```yaml
  Title: Kimi-Audio Technical Report
  model family: Kimi
  date created: 2025-04-25
  organization: Moonshot AI
  innovation: One open model for understanding, generating and conversing in audio, taking both continuous acoustic features and discrete semantic tokens as input.
  pretraining architecture: Decoder with parallel heads for text and audio tokens, flow-matching detokenizer
  pretraining task: Causal language modeling over audio and text (initialised from Qwen2.5-7B)
  fine-tuning task: Supervised fine-tuning
  training corpus: Over 13 million hours of audio, plus text
  optimizer: AdamW
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  extension: Kimi-Audio-7B-Instruct
  application: Speech recognition, audio question answering, spoken conversation
  has source code: https://github.com/MoonshotAI/Kimi-Audio, https://huggingface.co/moonshotai/Kimi-Audio-7B
  license: MIT license, Apache 2.0 for parts derived from Qwen2.5
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi K2](https://arxiv.org/abs/2507.20534)

  ```yaml
  Title: Kimi K2: Open Agentic Intelligence
  model family: Kimi
  date created: 2025-07-28
  organization: Moonshot AI
  innovation: 1-trillion-parameter Mixture-of-Experts model trained with the MuonClip optimizer (Muon plus QK-Clip) on 15.5T tokens with zero loss spikes, then post-trained with large-scale agentic data synthesis and reinforcement learning.
  pretraining architecture: Decoder (Mixture-of-Experts)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning on synthesised agentic data, Reinforcement learning
  training corpus: 15.5 trillion tokens
  optimizer: MuonClip
  number of parameters: 1T total, 32B activated
  maximum number of parameters (in million): 1000000
  hardware used: NVIDIA H800 GPUs
  extension: Kimi-K2-Instruct
  application: Agentic tool use, coding, reasoning
  has source code: https://github.com/MoonshotAI/Kimi-K2, https://huggingface.co/moonshotai/Kimi-K2-Base
  blog post: https://moonshotai.github.io/Kimi-K2/
  license: Modified MIT License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi Linear](https://arxiv.org/abs/2510.26692)

  ```yaml
  Title: Kimi Linear: An Expressive, Efficient Attention Architecture
  model family: Kimi
  date created: 2025-10-30
  organization: Moonshot AI
  innovation: A hybrid linear-attention architecture built on Kimi Delta Attention (KDA), mixed with Multi-Head Latent Attention, that beats full attention in fair comparisons while cutting the KV cache by up to 75% and speeding up long-context decoding.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid Kimi Delta Attention and MLA
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  training corpus: 1.4T tokens for the paper's comparisons; the released checkpoint was trained on 5.7T tokens
  optimizer: Muon (MuonClip)
  number of parameters: 48B total, 3B activated
  maximum number of parameters (in million): 48000
  extension: Kimi-Linear-48B-A3B-Instruct
  application: Long-context understanding, chat
  has source code: https://github.com/MoonshotAI/Kimi-Linear, https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi K2 Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking)

  ```yaml
  Title: Kimi K2 Thinking (model card)
  model family: Kimi
  date created: 2025-11-06
  organization: Moonshot AI
  innovation: A thinking agent that interleaves reasoning with tool calls and stays on course for 200 to 300 consecutive calls; quantization-aware training makes INT4 its native format.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Post-training with interleaved reasoning and tool use, quantization-aware training
  tokenization: Vocabulary of 160K
  number of parameters: 1T total, 32B activated
  maximum number of parameters (in million): 1000000
  application: Agentic research, coding, writing, reasoning
  has source code: https://huggingface.co/moonshotai/Kimi-K2-Thinking
  license: Modified MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi K2.5](https://arxiv.org/abs/2602.02276)

  ```yaml
  Title: Kimi K2.5: Visual Agentic Intelligence
  model family: Kimi
  date created: 2026-02-02
  organization: Moonshot AI
  innovation: Extends Kimi K2 into a native multimodal agentic model with a MoonViT-3D vision encoder for images and video, joint multimodal reinforcement learning, and an Agent Swarm setup for running sub-agents in parallel.
  pretraining architecture: Decoder (Mixture-of-Experts) with MoonViT-3D vision encoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, joint multimodal reinforcement learning
  training corpus: About 15T tokens of continued multimodal pre-training on top of Kimi K2
  optimizer: MuonClip
  number of parameters: 1.04T total, 32B activated
  maximum number of parameters (in million): 1040000
  hardware used: NVIDIA H800 GPUs
  application: Visual agents, coding, multimodal reasoning
  has source code: https://huggingface.co/moonshotai/Kimi-K2.5
  license: Modified MIT License
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi K2.6](https://huggingface.co/moonshotai/Kimi-K2.6)

  ```yaml
  Title: Kimi K2.6 (model card)
  model family: Kimi
  date created: 2026-04-20
  organization: Moonshot AI
  innovation: A multimodal agent model that can split a job among up to 300 sub-agents working in parallel over 4,000 coordinated steps, and turns prompts and images into working interfaces.
  pretraining architecture: Decoder, Mixture-of-Experts with MoonViT vision encoder
  pretraining task: Causal language modeling over text and visual input
  fine-tuning task: Post-training for coding and agent tasks
  number of parameters: 1T total, 32B activated
  maximum number of parameters (in million): 1000000
  extension: Kimi K2.7 Code
  application: Long-horizon coding, design, agent swarms
  has source code: https://huggingface.co/moonshotai/Kimi-K2.6
  blog post: https://www.kimi.com/ai-models/kimi-k2-6
  license: Modified MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Kimi K3](https://arxiv.org/abs/2607.24653)

  ```yaml
  Title: Kimi K3: Open Frontier Intelligence
  model family: Kimi
  date created: 2026-07-27
  organization: Moonshot AI
  innovation: A 2.8T-parameter open-weight model with native vision and a 1M-token context, built on Kimi Delta Attention, Attention Residuals and Stable LatentMoE, which together scale about 2.5 times more efficiently than Kimi K2.
  pretraining architecture: Decoder, Mixture-of-Experts with Kimi Delta Attention and Attention Residuals, plus vision encoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, multi-teacher on-policy distillation
  optimizer: Muon (Per-Head Muon)
  number of parameters: 2.8T total, 104B activated
  maximum number of parameters (in million): 2800000
  application: Long-horizon coding, agents, knowledge work, reasoning, vision
  has source code: https://huggingface.co/moonshotai/Kimi-K3
  license: Kimi K3 License
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

- [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)

  ```yaml
  Title: Kimi K3.1 Pro (model card)
  model family: Kimi
  date created: 2026-10-23
  organization: Moonshot AI
  innovation: Built from Kimi K3 through joint reinforcement learning across hundreds of domains, and replaces K3's full-attention layers with gated sparse attention to make 1M-token contexts cheaper.
  pretraining architecture: Decoder, Mixture-of-Experts with Kimi Delta Attention and Gated DeepSeek Sparse Attention, plus vision encoder
  pretraining task: Causal language modeling over text and images (post-training of Kimi K3)
  fine-tuning task: Reinforcement learning
  tokenization: Vocabulary of 160K
  number of parameters: 2.8T total, 104B activated
  maximum number of parameters (in million): 2800000
  application: Coding, 3D creation, financial research, long-horizon agents
  has source code: https://huggingface.co/moonshotai/Kimi-K3.1-Pro
  license: Kimi K3.1 Pro License
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

----------------------------------------
#### Renmin University of China, and Ant Group

- [LLaDA](https://arxiv.org/abs/2502.09992)

  ```yaml
  Title: Large Language Diffusion Models
  model family: LLaDA
  date created: 2025-02-14
  organization: Renmin University of China, Ant Group
  innovation: An 8B diffusion language model trained from scratch that performs on par with LLaMA 3 8B on in-context learning, showing that core language model abilities do not depend on left-to-right generation.
  pretraining architecture: Masked diffusion transformer without causal mask
  pretraining task: Masked token prediction (discrete diffusion)
  fine-tuning task: Supervised fine-tuning on 4.5 million pairs
  training corpus: 2.3 trillion tokens
  optimizer: AdamW
  number of parameters: 1B, 8B
  maximum number of parameters (in million): 8000
  hardware used: NVIDIA H800 GPUs
  hardware information: Pre-training the 8B model took 0.13 million H800 GPU hours.
  extension: LLaDA-8B-Instruct
  application: Text generation, dialogue, research on diffusion language models
  has source code: https://github.com/ML-GSAI/LLaDA, https://huggingface.co/GSAI-ML/LLaDA-8B-Base
  blog post: https://ml-gsai.github.io/LLaDA-demo/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model, diffusion model
  ```

- [LLaDA MoE v2](https://arxiv.org/abs/2608.03457)

  ```yaml
  Title: LLaDA MoE v2: Scaling Mixture-of-Experts Diffusion Language Models
  model family: LLaDA
  date created: 2026-08-04
  organization: Renmin University of China, Ant Group
  innovation: Derives scaling laws for Mixture-of-Experts diffusion language models and uses them to design a 30B model that approaches Qwen3 on several benchmarks with about 65% of its pre-training tokens.
  pretraining architecture: Masked diffusion transformer, Mixture-of-Experts
  pretraining task: Masked token prediction (discrete diffusion)
  fine-tuning task: Supervised fine-tuning
  training corpus: 23.5T tokens
  number of parameters: 30B total, 3B activated
  maximum number of parameters (in million): 30000
  extension: LLaDA-MoE-v2-30B-A3B-Instruct
  application: Text generation, reasoning, coding, research on diffusion language models
  has source code: https://huggingface.co/GSAI-ML/LLaDA-MoE-v2-30B-A3B-Base
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, diffusion model
  ```

----------------------------------------
#### Reka AI

- [Reka Flash 3](https://huggingface.co/RekaAI/reka-flash-3)

  ```yaml
  Title: Reka Flash 3 (model card)
  model family: Reka
  date created: 2025-03-11
  organization: Reka AI
  innovation: A 21B general-purpose reasoning model trained from scratch, meant for low-latency or on-device use, and released in a Llama-compatible format.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning on synthetic and public data, Reinforcement learning (RLOO with model-based and rule-based rewards)
  tokenization: cl100k_base
  number of parameters: 21B
  maximum number of parameters (in million): 21000
  extension: Reka Flash 3.1
  application: Reasoning, chat, coding
  has source code: https://huggingface.co/RekaAI/reka-flash-3
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### University of Hong Kong, and Huawei Noah's Ark Lab

- [Dream 7B](https://arxiv.org/abs/2508.15487)

  ```yaml
  Title: Dream 7B: Diffusion Large Language Models
  model family: Dream
  date created: 2025-04-02
  organization: University of Hong Kong, Huawei Noah's Ark Lab
  innovation: A diffusion language model initialised from an autoregressive one, with noise rescheduled per token according to context; it beats earlier open diffusion models with about a quarter of LLaDA's training tokens.
  pretraining architecture: Masked diffusion transformer (Qwen2.5-7B configuration)
  pretraining task: Masked token prediction (discrete diffusion)
  fine-tuning task: Supervised fine-tuning
  training corpus: 580 billion tokens of text, mathematics and code
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  extension: Dream-Instruct, Dream-Coder, DreamOn
  application: Text generation, planning, infilling, coding
  has source code: https://github.com/DreamLM/Dream, https://huggingface.co/Dream-org/Dream-v0-Base-7B
  blog post: https://hkunlp.github.io/blog/2025/dream/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, diffusion model
  ```

----------------------------------------
#### Huawei

- [Pangu Ultra](https://arxiv.org/abs/2504.07866)

  ```yaml
  Title: Pangu Ultra: Pushing the Limits of Dense Large Language Models on Ascend NPUs
  model family: Pangu
  date created: 2025-04-10
  organization: Huawei
  innovation: A 135B dense model trained on Huawei's Ascend NPUs, using depth-scaled sandwich normalization to stabilise training of a very deep network.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  training corpus: 13.2 trillion tokens
  optimizer: AdamW
  number of parameters: 135B
  maximum number of parameters (in million): 135000
  hardware used: 8,192 Huawei Ascend NPUs
  application: Reasoning, chat, long-context understanding (128K tokens)
  license: Closed source, available to Huawei commercial customers
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### ByteDance Seed

- [Seed1.5-Thinking](https://arxiv.org/abs/2504.13914)

  ```yaml
  Title: Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning
  model family: Seed
  date created: 2025-04-10
  organization: ByteDance Seed
  innovation: A relatively small Mixture-of-Experts reasoning model that thinks before answering and is trained mainly with large-scale reinforcement learning, reaching strong results on math, coding and science benchmarks.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  number of parameters: 200B total, 20B activated
  maximum number of parameters (in million): 200000
  application: Mathematical reasoning, competitive programming, science, creative writing
  license: Closed source, available through API (Volcano Engine)
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Seed-Coder](https://arxiv.org/abs/2506.03524)

  ```yaml
  Title: Seed-Coder: Let the Code Model Curate Data for Itself
  model family: Seed
  date created: 2025-06-04
  organization: ByteDance Seed
  innovation: Replaces hand-written filtering rules with language models that score and filter the code used for pre-training, so that curating data needs very little human effort.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, fill-in-the-middle
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization (Instruct), Reinforcement learning (Reasoning)
  training corpus: 6 trillion tokens of code and code- and mathematics-related web data, covering 89 programming languages
  number of parameters: 8.2B
  maximum number of parameters (in million): 8200
  extension: Seed-Coder-8B-Instruct, Seed-Coder-8B-Reasoning
  application: Code generation, completion, editing and reasoning, software engineering
  has source code: https://github.com/ByteDance-Seed/Seed-Coder, https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Base
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Seed-OSS](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct)

  ```yaml
  Title: Seed-OSS Open-Source Models (model card)
  model family: Seed
  date created: 2025-08-20
  organization: ByteDance Seed
  innovation: Lets users set a thinking budget that controls how long the model reasons, and is natively trained on contexts of up to 512K tokens; base models are released both with and without synthetic instruction data.
  pretraining architecture: Decoder with grouped-query attention
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning
  training corpus: 12T tokens
  tokenization: Vocabulary of 155K
  number of parameters: 36B
  maximum number of parameters (in million): 36000
  extension: Seed-OSS-36B-Base, Seed-OSS-36B-Base-woSyn, Seed-OSS-36B-Instruct
  application: Reasoning, agent tasks, long documents
  has source code: https://github.com/ByteDance-Seed/seed-oss, https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Xiaomi

- [MiMo-7B](https://arxiv.org/abs/2505.07608)

  ```yaml
  Title: MiMo: Unlocking the Reasoning Potential of Language Model -- From Pretraining to Posttraining
  model family: MiMo
  date created: 2025-05-12
  organization: Xiaomi
  innovation: A small model designed for reasoning from pre-training onwards; reinforcement learning uses 130K verifiable problems and a code reward that depends on how difficult each test case is.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling, multi-token prediction
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (modified GRPO)
  training corpus: About 25 trillion tokens
  optimizer: AdamW
  number of parameters: 7B
  maximum number of parameters (in million): 7000
  extension: MiMo-7B-RL, MiMo-7B-RL-Zero, MiMo-VL-7B
  application: Mathematical reasoning, coding
  has source code: https://github.com/XiaomiMiMo/MiMo, https://huggingface.co/XiaomiMiMo/MiMo-7B-Base
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780)

  ```yaml
  Title: MiMo-V2-Flash Technical Report
  model family: MiMo
  date created: 2026-01-06
  organization: Xiaomi
  innovation: Mixture-of-Experts model for fast reasoning and agentic tasks, using hybrid attention (sliding-window with a 128-token window and global attention in a 5:1 ratio) and multi-token prediction; pretrained in FP8 with a native 32K context later extended to 256K.
  pretraining architecture: Decoder (Mixture-of-Experts, hybrid sliding-window attention)
  pretraining task: Causal language modeling, Multi-token prediction
  training corpus: 27 trillion tokens
  optimizer: AdamW
  number of parameters: 309B total, 15B active
  maximum number of parameters (in million): 309000
  extension: MiMo-V2-Flash-Base
  application: Reasoning, coding, agents
  has source code: https://github.com/XiaomiMiMo/MiMo-V2-Flash, https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiMo-V2.5](https://huggingface.co/XiaomiMiMo/MiMo-V2.5)

  ```yaml
  Title: MiMo-V2.5 (model card)
  model family: MiMo
  date created: 2026-04-28
  organization: Xiaomi
  innovation: Adds vision and audio encoders to the MiMo-V2-Flash backbone so one model handles text, images, video and audio; a larger text-only Pro version targets tasks with thousands of tool calls.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid sliding-window and global attention
  pretraining task: Causal language modeling over text, image, video and audio, multi-token prediction
  fine-tuning task: Supervised fine-tuning, agentic Reinforcement learning, multi-teacher on-policy distillation
  training corpus: About 48T tokens (V2.5), 27T tokens (V2.5-Pro)
  number of parameters: 310B (15B activated, V2.5), 1.02T (42B activated, V2.5-Pro)
  maximum number of parameters (in million): 1020000
  extension: MiMo-V2.5-Pro
  application: Agents, software engineering, multimodal understanding
  has source code: https://huggingface.co/XiaomiMiMo/MiMo-V2.5, https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro
  blog post: https://mimo.xiaomi.com/mimo-v2-5
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [MiMo-V2.6](https://arxiv.org/abs/2610.11959)

  ```yaml
  Title: MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement
  model family: MiMo
  date created: 2026-10-08
  organization: Xiaomi
  innovation: Scales up reinforcement learning itself, with billions of tokens per update, coding, general, visual and cybersecurity tasks mixed in one run, and an agentic grader that compares solutions with each other to reward shorter, better ones.
  pretraining architecture: Decoder, Mixture-of-Experts with sliding-window and global attention, plus vision and audio encoders
  pretraining task: Causal language modeling over text, image, video and audio
  fine-tuning task: Mid-training, Reinforcement learning (asynchronous GRPO), multi-teacher on-policy distillation
  training corpus: 30T tokens (Pro), 48T tokens (Flash)
  optimizer: AdamW in pre-training, a Muon variant (Muown) afterwards
  number of parameters: 310B (15B activated, Flash), 1.02T (42B activated, Pro)
  maximum number of parameters (in million): 1020000
  extension: MiMo-V2.6-Pro, MiMo-V2.6-Flash
  application: Coding and general agents, visual coding, cybersecurity, multimodal understanding
  has source code: https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL, https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Prime Intellect

- [INTELLECT-2](https://arxiv.org/abs/2505.07291)

  ```yaml
  Title: INTELLECT-2: A Reasoning Model Trained Through Globally Decentralized Reinforcement Learning
  model family: INTELLECT
  date created: 2025-05-12
  organization: Prime Intellect
  innovation: The first 32B model trained by globally distributed reinforcement learning, in which a changing swarm of independent machines generates the rollouts and a verification scheme checks work from untrusted contributors.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of QwQ-32B)
  fine-tuning task: Reinforcement learning (GRPO with modified clipping)
  training corpus: 285K mathematics and coding tasks
  number of parameters: 32B
  maximum number of parameters (in million): 32000
  application: Mathematics, coding, research on decentralized training
  has source code: https://github.com/PrimeIntellect-ai/prime-rl, https://huggingface.co/PrimeIntellect/INTELLECT-2
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [INTELLECT-3](https://arxiv.org/abs/2512.16144)

  ```yaml
  Title: INTELLECT-3: Technical Report
  model family: INTELLECT
  date created: 2025-12-18
  organization: Prime Intellect
  innovation: Released together with the full stack that produced it, including the prime-rl framework for large-scale asynchronous reinforcement learning and an open hub of training environments.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (post-training of GLM-4.5-Air-Base)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  optimizer: Muon
  number of parameters: 106B total, 12B activated
  maximum number of parameters (in million): 106000
  hardware used: NVIDIA H200 GPUs
  hardware information: Reinforcement learning scaled up to 512 GPUs.
  application: Mathematics, coding, science, agent tasks
  has source code: https://github.com/PrimeIntellect-ai/prime-rl, https://huggingface.co/PrimeIntellect/INTELLECT-3
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [INTELLECT-4](https://arxiv.org/abs/2612.35428)

  ```yaml
  Title: Intellect-4
  model family: INTELLECT
  date created: 2026-12-21
  organization: Prime Intellect
  innovation: Trained inside its own agent harness as a recursive language model that writes Python in a persistent kernel, calls tools from code, compacts its context and delegates subtasks to sub-agents.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (post-training of DeepSeek-V4-Flash-Base)
  fine-tuning task: Supervised fine-tuning, asynchronous Reinforcement learning
  training corpus: 136B tokens for supervised fine-tuning, 0.6T tokens for reinforcement learning
  optimizer: Muon, AdamW
  number of parameters: 284B total, 13B activated
  maximum number of parameters (in million): 284000
  hardware used: NVIDIA B200 GPUs
  hardware information: Reinforcement learning took about 9.5 days on 456 GPUs.
  application: Long-running agents, coding, knowledge work
  has source code: https://github.com/PrimeIntellect-ai/prime-rl, https://huggingface.co/PrimeIntellect/INTELLECT-4
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### rednote hi lab

- [dots.llm1](https://arxiv.org/abs/2506.05767)

  ```yaml
  Title: dots.llm1 Technical Report
  model family: dots
  date created: 2025-06-06
  organization: rednote hi lab
  innovation: An open Mixture-of-Experts model that matches Qwen2.5-72B after pre-training on 11.2T tokens with no synthetic data; intermediate checkpoints are released for research.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning
  training corpus: 11.2 trillion tokens of high-quality real (non-synthetic) data
  optimizer: AdamW
  number of parameters: 142B total, 14B activated
  maximum number of parameters (in million): 142000
  hardware used: NVIDIA H800 GPUs
  extension: dots.llm1.inst
  application: Chat, text generation
  has source code: https://github.com/rednote-hilab/dots.llm1, https://huggingface.co/rednote-hilab/dots.llm1.base
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Inception Labs

- [Mercury](https://arxiv.org/abs/2506.17298)

  ```yaml
  Title: Mercury: Ultra-Fast Language Models Based on Diffusion
  model family: Mercury
  date created: 2025-06-17
  organization: Inception Labs
  innovation: Commercial diffusion language models that predict many tokens in parallel; Mercury Coder Mini and Small were measured at 1,109 and 737 tokens per second on NVIDIA H100 GPUs, at quality comparable to speed-optimised models.
  pretraining architecture: Diffusion transformer
  pretraining task: Denoising (discrete diffusion)
  training corpus: Trillions of tokens of web, curated real and synthetic data
  number of parameters: Not disclosed
  hardware used: NVIDIA H100 GPUs
  extension: Mercury Coder Mini, Mercury Coder Small
  application: Low-latency code generation and completion
  license: Closed source, available through API
  research problem: Large Language Models (LLMs), transformer model, diffusion model
  ```

----------------------------------------
#### NAVER Cloud

- [HyperCLOVA X THINK](https://arxiv.org/abs/2506.22403)

  ```yaml
  Title: HyperCLOVA X THINK Technical Report
  model family: HyperCLOVA X
  date created: 2025-06-27
  organization: NAVER Cloud
  innovation: The first reasoning-focused model of the HyperCLOVA X family, built for Korean and English; it offers both a detailed-reasoning mode and a concise-answer mode, with controllable reasoning length.
  pretraining architecture: Decoder with Peri-Layer Normalization
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (verifiable rewards, human feedback)
  training corpus: About 6 trillion Korean and English tokens, including synthetic Korean data
  number of parameters: Not disclosed
  extension: Vision-augmented variant
  application: Korean and English reasoning, translation, question answering
  license: Proprietary
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Baidu

- [ERNIE 4.5](https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-PT)

  ```yaml
  Title: ERNIE 4.5 (model card)
  model family: ERNIE
  date created: 2025-06-30
  organization: Baidu
  innovation: An open model family whose Mixture-of-Experts versions are pre-trained jointly on text and images, with routing isolated by modality so that neither modality hinders the other.
  pretraining architecture: Decoder, heterogeneous multimodal Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Unified Preference Optimization
  number of parameters: 300B total, 47B activated (ERNIE-4.5-300B-A47B)
  maximum number of parameters (in million): 300000
  application: Text understanding and generation; vision language variants for image understanding
  has source code: https://github.com/PaddlePaddle/ERNIE, https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-PT
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [ERNIE 5.0](https://arxiv.org/abs/2602.04705)

  ```yaml
  Title: ERNIE 5.0 Technical Report
  model family: ERNIE
  date created: 2026-02-04
  organization: Baidu
  innovation: A natively autoregressive trillion-parameter model that both understands and generates text, images, video and audio, trained under one next-group-of-tokens objective; elastic training yields a family of smaller sub-models from a single pre-training run.
  pretraining architecture: Decoder, ultra-sparse Mixture-of-Experts with modality-agnostic expert routing
  pretraining task: Next-group-of-tokens prediction over text, image, video and audio
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  number of parameters: Trillion-parameter scale (exact size not disclosed)
  application: Multimodal understanding and generation, reasoning, coding, agents
  license: Closed source
  research problem: Large Language Models (LLMs), transformer model
  ```

- [ERNIE 5.5 Flash](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)

  ```yaml
  Title: ERNIE 5.5 Flash (model cards)
  model family: ERNIE
  date created: 2026-11-05
  organization: Baidu
  innovation: Caches one entry per 128 tokens of history in most layers and uses sparse attention in the rest, keeping memory small at a 1M-token context; Baidu published the raw base model before the post-trained preview.
  pretraining architecture: Decoder, Mixture-of-Experts with Heavily Compressed Attention and sparse attention
  pretraining task: Causal language modeling, multi-token prediction
  fine-tuning task: Mid-training and ongoing post-training (Preview)
  training corpus: 33.5 trillion tokens
  tokenization: Vocabulary of 201,216
  number of parameters: 280B total, 14B activated
  maximum number of parameters (in million): 280000
  extension: ERNIE-5.5-Flash-Base, ERNIE-5.5-Flash-Preview
  application: Coding, 3D modeling, knowledge work, content creation
  has source code: https://huggingface.co/baidu/ERNIE-5.5-Flash-Base, https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview
  blog post: https://ernie.baidu.com/release/ernie-5-5-flash-preview/
  license: ERNIE 5.5 Flash Base Model License (Base), Apache 2.0 (Preview)
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### StepFun

- [Step-3](https://arxiv.org/abs/2507.19427)

  ```yaml
  Title: Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding
  model family: Step
  date created: 2025-07-25
  organization: StepFun
  innovation: A multimodal Mixture-of-Experts model designed together with its serving system to cut decoding cost, using Multi-Matrix Factorization Attention (MFA) and Attention-FFN Disaggregation to beat DeepSeek-V3 on decoding throughput.
  pretraining architecture: Decoder, Mixture-of-Experts with Multi-Matrix Factorization Attention, plus vision encoder
  pretraining task: Causal language modeling
  number of parameters: 321B total (316B language model plus 5B vision encoder), 38B activated
  maximum number of parameters (in million): 321000
  hardware used: NVIDIA H800, H20, A800 or Huawei Ascend 910B
  application: Multimodal reasoning, chat
  has source code: https://huggingface.co/stepfun-ai/step3
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Step 3.5 Flash](https://arxiv.org/abs/2602.10604)

  ```yaml
  Title: Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters
  model family: Step
  date created: 2026-02-11
  organization: StepFun
  innovation: A sparse Mixture-of-Experts model built for fast agents, combining 3:1 sliding-window and full attention with multi-token prediction, and a reinforcement learning framework that mixes verifiable signals with preference feedback.
  pretraining architecture: Decoder, Mixture-of-Experts with sliding-window and full attention
  pretraining task: Causal language modeling, multi-token prediction
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (RLVR and RLHF)
  training corpus: About 17.6T tokens of pre-training and 750B tokens of mid-training
  optimizer: Muon
  number of parameters: 196B total, 11B activated
  maximum number of parameters (in million): 196000
  hardware used: 4,096 NVIDIA H800 GPUs
  application: Agents, coding, mathematics, tool use
  has source code: https://huggingface.co/stepfun-ai/Step-3.5-Flash
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Step 3.7 Flash](https://huggingface.co/stepfun-ai/Step-3.7-Flash)

  ```yaml
  Title: Step 3.7 Flash (model card)
  model family: Step
  date created: 2026-05-28
  organization: StepFun
  innovation: A fast vision language model for high-volume agent workloads, activating about 11B parameters per token and offering three selectable reasoning levels to balance speed, cost and depth.
  pretraining architecture: Decoder, sparse Mixture-of-Experts with vision encoder
  pretraining task: Causal language modeling over text and images
  number of parameters: 198B total (196B language, 1.8B vision), about 11B activated
  maximum number of parameters (in million): 198000
  application: Document parsing, search agents, coding agents
  has source code: https://huggingface.co/stepfun-ai/Step-3.7-Flash
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Step 5 Preview](https://huggingface.co/stepfun-ai/Step-5-Preview)

  ```yaml
  Title: Step 5 Preview (model card)
  model family: Step
  date created: 2026-09-20
  organization: StepFun
  innovation: StepFun's flagship for agentic work, able to carry out long tasks with repeated tool calls, checks and revisions over a context of up to 1M tokens, with particular strength in finance.
  pretraining architecture: Decoder, sparse Mixture-of-Experts
  pretraining task: Causal language modeling over text and images
  number of parameters: 600B total, 27B activated
  maximum number of parameters (in million): 600000
  application: Software engineering, financial analysis, professional knowledge work
  has source code: https://huggingface.co/stepfun-ai/Step-5-Preview
  blog post: https://www.stepfun.com/step-5-preview
  license: StepFun Model License 1.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Arcee AI

- [AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B)

  ```yaml
  Title: AFM-4.5B (model card)
  model family: Arcee Foundation Models
  date created: 2025-07-29
  organization: Arcee AI
  innovation: A small enterprise model that emphasises data quality, using a corpus curated with DatologyAI, and replaces SwiGLU with ReLU-squared activations so the network can be made sparse.
  pretraining architecture: Decoder with grouped-query attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  training corpus: 8 trillion tokens (6.5 trillion general, 1.5 trillion mid-training with more mathematics and code)
  number of parameters: 4.5B
  maximum number of parameters (in million): 4500
  extension: AFM-4.5B-Base
  application: Enterprise assistants from cloud to edge
  has source code: https://huggingface.co/arcee-ai/AFM-4.5B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Trinity Large](https://arxiv.org/abs/2602.17004)

  ```yaml
  Title: Arcee Trinity Large Technical Report
  model family: Trinity
  date created: 2026-02-19
  organization: Arcee AI
  innovation: An open sparse Mixture-of-Experts model with interleaved local and global attention, gated attention and a new load-balancing method (SMEBU); all three Trinity models finished training without a single loss spike.
  pretraining architecture: Decoder, Mixture-of-Experts with interleaved local and global gated attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning
  training corpus: 17 trillion tokens (Large); 10 trillion tokens (Nano and Mini)
  optimizer: Muon
  tokenization: BPE, vocabulary of 200,000
  number of parameters: 6B (1B activated, Nano), 26B (3B activated, Mini), 400B (13B activated, Large)
  maximum number of parameters (in million): 400000
  hardware used: 2,048 NVIDIA B300 GPUs (Large), 512 NVIDIA H200 GPUs (Nano and Mini)
  extension: Trinity Nano, Trinity Mini, Trinity Large Preview, Trinity Large Thinking
  application: Chat, reasoning, agents
  has source code: https://huggingface.co/arcee-ai/Trinity-Large-Base
  license: OpenMDW License 1.1
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Meituan

- [LongCat-Flash](https://arxiv.org/abs/2509.01322)

  ```yaml
  Title: LongCat-Flash Technical Report
  model family: LongCat
  date created: 2025-09-01
  organization: Meituan
  innovation: A Mixture-of-Experts model whose zero-computation experts let it activate between 18.6B and 31.3B parameters depending on the token, plus shortcut-connected MoE to overlap computation and communication; pre-trained on over 20T tokens in 30 days.
  pretraining architecture: Decoder, Mixture-of-Experts with zero-computation experts and shortcut-connected MoE
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  training corpus: More than 20 trillion tokens
  optimizer: Adam
  tokenization: BPE
  number of parameters: 560B total, 18.6B to 31.3B activated (about 27B on average)
  maximum number of parameters (in million): 560000
  hardware used: NVIDIA H800 GPUs (inference)
  hardware information: Inference runs at over 100 tokens per second on H800 GPUs.
  extension: LongCat-Flash-Chat, LongCat-Flash-Thinking
  application: Agentic tasks, tool use, chat
  has source code: https://github.com/meituan-longcat/LongCat-Flash-Chat, https://huggingface.co/meituan-longcat/LongCat-Flash-Chat
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [LongCat-2.5](https://huggingface.co/meituan-longcat/LongCat-2.5)

  ```yaml
  Title: LongCat-2.5 (model card and blog post)
  model family: LongCat
  date created: 2026-11-02
  organization: Meituan
  innovation: Adds native vision to the 1.6-trillion-parameter LongCat-2.0 by turning image features into discrete tokens that share a semantic space with text, and is optimised for Chinese-made AI accelerators.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling over text and visual tokens
  fine-tuning task: Supervised fine-tuning, agentic Reinforcement learning, multi-teacher distillation
  number of parameters: 1.6T total, about 48B activated
  maximum number of parameters (in million): 1600000
  hardware used: Domestic (Chinese) AI accelerators
  application: Long-horizon coding, agents, visual and 3D design
  has source code: https://huggingface.co/meituan-longcat/LongCat-2.5
  blog post: https://longcat.ai/blog/longcat-2.5/
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Preferred Networks

- [PLaMo 2](https://arxiv.org/abs/2509.04897)

  ```yaml
  Title: PLaMo 2 Technical Report
  model family: PLaMo
  date created: 2025-09-05
  organization: Preferred Networks
  innovation: Japanese-focused models that start from a hybrid Mamba and sliding-window attention design and move to full attention through continual pre-training; pruning yields an 8B model on par with the team's earlier 100B model.
  pretraining architecture: Hybrid Samba-based decoder (Mamba with attention)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, model merging
  training corpus: Web, code and extensive synthetic data
  tokenization: Vocabulary of 100,000
  number of parameters: 8B, 31B
  maximum number of parameters (in million): 31000
  extension: PLaMo 2.1 8B
  application: Japanese text generation, instruction following
  has source code: https://huggingface.co/pfnet/plamo-2-8b
  license: PLaMo Community License
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

----------------------------------------
#### Mohamed bin Zayed University of Artificial Intelligence

- [K2-Think](https://arxiv.org/abs/2509.07604)

  ```yaml
  Title: K2-Think: A Parameter-Efficient Reasoning System
  model family: K2-Think
  date created: 2025-09-09
  organization: Mohamed bin Zayed University of Artificial Intelligence
  innovation: A 32B reasoning system that rivals much larger models by combining post-training with planning before reasoning, test-time scaling and speculative decoding on inference-optimised hardware.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (post-training of Qwen2.5-32B)
  fine-tuning task: Supervised fine-tuning on long chains of thought, Reinforcement learning (verifiable rewards)
  number of parameters: 32B
  maximum number of parameters (in million): 32000
  application: Mathematical reasoning, science, coding
  has source code: https://github.com/MBZUAI-IFM/K2-Think-SFT, https://huggingface.co/IFM/K2-Think
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Swiss AI Initiative

- [Apertus](https://arxiv.org/abs/2509.14233)

  ```yaml
  Title: Apertus: Democratizing Open and Compliant LLMs for Global Language Environments
  model family: Apertus
  date created: 2025-09-17
  organization: Swiss AI Initiative
  innovation: Fully open models trained only on openly available data that respects robots.txt opt-outs, use the Goldfish loss to suppress verbatim memorisation, and allocate 40% of pre-training data to non-English text across more than 1,800 languages.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (Goldfish objective)
  fine-tuning task: Supervised fine-tuning, alignment to the Swiss AI Charter
  training corpus: 15T tokens from more than 1,800 languages
  number of parameters: 8B, 70B
  maximum number of parameters (in million): 70000
  hardware used: Up to 4,096 GPUs
  hardware information: The main run used about 6 million GPU hours.
  extension: Apertus-Instruct
  application: Multilingual chat and text generation
  has source code: https://github.com/swiss-ai, https://huggingface.co/swiss-ai/Apertus-70B-2509
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Apertus 1.5](https://arxiv.org/abs/2610.15542)

  ```yaml
  Title: Apertus 1.5: From Open Text Models to Open Multimodal Reasoners
  model family: Apertus
  date created: 2026-07-24
  organization: Swiss AI Initiative
  innovation: Extends the fully open Apertus models to image and audio input through the tokenizer, without changing the architecture, widens the context to 262,144 tokens and adds an optional thinking mode.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (continued pre-training of Apertus 1.0)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (RLVR), Direct Preference Optimization, charter alignment
  training corpus: 4T additional tokens for the 8B model and 2T for the 70B model, covering text, image and audio
  tokenization: Apertus tokenizer (131,072) extended with image and audio tokens
  number of parameters: 8B, 70B
  maximum number of parameters (in million): 70000
  hardware used: NVIDIA GH200 (Alps supercomputer, CSCS)
  hardware information: Training grew from about 150 to 600 GH200 nodes.
  extension: Apertus Mini
  application: Multilingual chat, reasoning, document and image understanding, speech recognition
  has source code: https://huggingface.co/swiss-ai/Apertus-v1.5-70B
  blog post: https://ai.epfl.ch/apertus-1-5-building-the-next-generation-of-open-ai-infrastructure/
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### King Abdullah University of Science and Technology

- [Hala](https://arxiv.org/abs/2509.14008)

  ```yaml
  Title: Hala Technical Report: Building Arabic-Centric Instruction & Translation Models at Scale
  model family: Hala
  date created: 2025-09-17
  organization: King Abdullah University of Science and Technology
  innovation: Overcomes the shortage of Arabic instruction data by training a small translator to convert high-quality English instructions, then tuning a range of compact models on the result.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (fine-tuning of existing base models)
  fine-tuning task: Instruction tuning, model merging
  training corpus: Million-scale Arabic instruction corpus translated from English
  number of parameters: 350M, 700M, 1.2B, 9B
  maximum number of parameters (in million): 9000
  application: Arabic instruction following, Arabic-English translation
  has source code: https://huggingface.co/hammh0a/Hala-9B
  license: CC BY-NC 4.0 (9B)
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### ServiceNow

- [Apriel-1.5-15B-Thinker](https://arxiv.org/abs/2510.01141)

  ```yaml
  Title: Apriel-1.5-15b-Thinker
  model family: Apriel
  date created: 2025-10-01
  organization: ServiceNow
  innovation: Reaches strong multimodal reasoning on a single GPU without reinforcement learning, by deepening Pixtral 12B and continuing pre-training in stages on text and images.
  pretraining architecture: Decoder with vision encoder
  pretraining task: Causal language modeling over text and images (continued pre-training of Pixtral-12B)
  fine-tuning task: Supervised fine-tuning on text-only reasoning traces
  number of parameters: 15B
  maximum number of parameters (in million): 15000
  extension: Apriel-1.6-15B-Thinker
  application: Multimodal reasoning, mathematics, coding, tool use
  has source code: https://huggingface.co/ServiceNow-AI/Apriel-1.5-15b-Thinker
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Apriel Agent Preview](https://arxiv.org/abs/2612.25636)

  ```yaml
  Title: Apriel Agent Preview: Efficient Post-Training for Enterprise Agents
  model family: Apriel
  date created: 2026-12-15
  organization: ServiceNow
  innovation: Improves enterprise agent skills on a modest budget by generating verifiable tasks that target the base model's weak spots, then distilling and merging several specialists into one model.
  pretraining architecture: Decoder, Mixture-of-Experts with vision encoder
  pretraining task: Causal language modeling (post-training of Gemma 4 26B-A4B)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO), distillation, model merging
  training corpus: Synthetic agentic tasks from AutoSynthData
  optimizer: AdamW
  number of parameters: 26B total, 4B activated
  maximum number of parameters (in million): 26000
  hardware used: NVIDIA H100 80GB GPUs
  hardware information: The full recipe took about 12,500 GPU hours.
  application: Workflow automation, customer service, spreadsheet analysis
  has source code: https://huggingface.co/ServiceNow-AI/Apriel-Agent-26B-A4B-Preview
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Ant Group

- [Ling 2.0](https://arxiv.org/abs/2510.22115)

  ```yaml
  Title: Every Activation Boosted: Scaling General Reasoner to 1 Trillion Open Language Foundation
  model family: Ling
  date created: 2025-10-25
  organization: Ant Group
  innovation: A family of sparse Mixture-of-Experts models up to one trillion parameters, trained with FP8 and reasoning-heavy data, achieving up to seven times the compute efficiency of dense models.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  training corpus: 20T tokens, with the share of reasoning data raised from 32% to 46% during pre-training
  optimizer: AdamW
  tokenization: Vocabulary of 156K
  number of parameters: 16B (1.4B activated), 103B (6.1B activated), 1T (51B activated)
  maximum number of parameters (in million): 1000000
  extension: Ling-mini-2.0, Ling-flash-2.0, Ling-1T
  application: Reasoning, code generation, chat
  has source code: https://github.com/inclusionAI/Ling-V2, https://huggingface.co/inclusionAI/Ling-1T
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

- [LLaDA2.0](https://arxiv.org/abs/2512.15745)

  ```yaml
  Title: LLaDA2.0: Scaling Up Diffusion Language Models to 100B
  model family: LLaDA
  date created: 2025-12-10
  organization: Ant Group
  innovation: Scales diffusion language models to 100B parameters by converting the pre-trained autoregressive Ling 2.0 models instead of training from scratch, moving through block diffusion, full-sequence diffusion and back.
  pretraining architecture: Block diffusion, Mixture-of-Experts transformer
  pretraining task: Masked token prediction (block diffusion), continued pre-training of Ling 2.0
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  number of parameters: 16B (mini), 100B (flash)
  maximum number of parameters (in million): 100000
  extension: LLaDA2.0-mini, LLaDA2.0-flash
  application: Fast parallel text generation, coding, mathematics
  has source code: https://huggingface.co/inclusionAI/LLaDA2.0-flash, https://huggingface.co/inclusionAI/LLaDA2.0-mini
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model, diffusion model
  ```

- [Ling 2.6 and Ring 2.6](https://arxiv.org/abs/2606.15079)

  ```yaml
  Title: Ling and Ring 2.6 Technical Report: Efficient and Instant Agentic Intelligence at Trillion-Parameter Scale
  model family: Ling
  date created: 2026-06-13
  organization: Ant Group
  innovation: Upgrades the Ling 2.0 base models instead of retraining them, retrofitting a hybrid of Lightning Attention and MLA; Ling 2.6 targets instant responses and Ring 2.6 deeper reasoning, trained with the KPop reinforcement learning framework.
  pretraining architecture: Decoder, Mixture-of-Experts with hybrid Lightning Attention and MLA
  pretraining task: Causal language modeling (continued pre-training of Ling 2.0)
  fine-tuning task: Supervised fine-tuning, preference alignment, distillation, Reinforcement learning
  training corpus: About 9.6T tokens of continued pre-training
  tokenization: Vocabulary of 157,184
  number of parameters: 104B (Flash), 1T
  maximum number of parameters (in million): 1000000
  extension: Ling-2.6-flash, Ling-2.6-1T, Ring-2.6-1T
  application: Agents, coding, search, tool use, reasoning
  has source code: https://huggingface.co/inclusionAI/Ling-2.6-1T, https://huggingface.co/inclusionAI/Ring-2.6-1T
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model, linear attention
  ```

----------------------------------------
#### Liquid AI

- [LFM2](https://arxiv.org/abs/2511.23404)

  ```yaml
  Title: LFM2 Technical Report
  model family: LFM
  date created: 2025-11-28
  organization: Liquid AI
  innovation: On-device models whose backbone was found by architecture search on the target hardware, mixing gated short convolutions with a few attention blocks for up to twice the CPU speed of similarly sized models.
  pretraining architecture: Hybrid decoder with gated short convolutions and grouped-query attention; one Mixture-of-Experts variant
  pretraining task: Causal language modeling with knowledge distillation
  fine-tuning task: Supervised fine-tuning, length-normalized preference optimization, model merging
  training corpus: 10 to 12T tokens
  tokenization: Byte-level BPE, vocabulary of 65,536
  number of parameters: 350M, 700M, 1.2B, 2.6B, 8.3B (1.5B activated)
  maximum number of parameters (in million): 8300
  extension: LFM2-VL, LFM2-Audio, LFM2-ColBERT
  application: Edge and on-device assistants, vision, speech, retrieval
  has source code: https://huggingface.co/LiquidAI/LFM2-2.6B
  license: LFM Open License v1.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [LFM3](https://arxiv.org/abs/2612.00514)

  ```yaml
  Title: LFM3 Technical Report
  model family: LFM
  date created: 2026-11-30
  organization: Liquid AI
  innovation: Six edge models for text, vision, speech, combined audio and vision, and fast decisions, all sharing one backbone in which only a quarter of the layers keep a cache that grows with context.
  pretraining architecture: Hybrid decoder with gated short convolutions, sliding-window attention and global attention
  pretraining task: Causal language modeling; multimodal variants over images, video and audio
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, multi-teacher on-policy distillation
  training corpus: 22T tokens
  tokenization: Vocabulary of 128,000
  number of parameters: 1.73B
  maximum number of parameters (in million): 1730
  extension: LFM3-1.7B, LFM3-VL-2B, LFM3-Audio-2B, LFM3-Omni-2B, d1-2B, d1-Omni-2B
  application: Local agents, tool calling, speech, vision on phones and laptops
  has source code: https://huggingface.co/LiquidAI/LFM3-1.7B
  blog post: https://www.liquid.ai/blog/lfm3
  license: LFM Open License v1.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Boss Zhipin

- [Nanbeige4-3B](https://arxiv.org/abs/2512.06266)

  ```yaml
  Title: Nanbeige4-3B Technical Report: Exploring the Frontier of Small Language Models
  model family: Nanbeige
  date created: 2025-12-06
  organization: Boss Zhipin
  innovation: A 3B model trained on far more data than is usual for its size, with a schedule that shifts to better data mixtures stage by stage and a distillation method that combines token-level and preference losses.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning (over 30 million instructions), Dual Preference Distillation, Reinforcement learning
  training corpus: 23T tokens
  number of parameters: 3B
  maximum number of parameters (in million): 3000
  extension: Nanbeige4-3B-Thinking
  application: Mathematics, science, coding, tool use
  has source code: https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Tsinghua University, Peng Cheng Laboratory, and Beijing Houdu Technology

- [PCMind-2.1-Kaiyuan-2B](https://arxiv.org/abs/2512.07612)

  ```yaml
  Title: PCMind-2.1-Kaiyuan-2B Technical Report
  model family: PCMind
  date created: 2025-12-08
  organization: Tsinghua University, Peng Cheng Laboratory, Beijing Houdu Technology
  innovation: A fully open 2B model showing how to pre-train well on limited resources: open datasets are benchmarked by quality quantile, scarce good data is repeated selectively, and samples are ordered by quality.
  pretraining architecture: Decoder with QK-Norm
  pretraining task: Causal language modeling
  training corpus: Mixture of open-source datasets, used in five phases
  number of parameters: 2B
  maximum number of parameters (in million): 2000
  hardware used: Huawei Ascend 910A accelerators
  application: Text generation, research on data-efficient pre-training
  has source code: https://huggingface.co/thu-pacman/PCMind-2.1-Kaiyuan-2B
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Kakao

- [Kanana-2](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct)

  ```yaml
  Title: Kanana-2 (model card)
  model family: Kanana
  date created: 2025-12-19
  organization: Kakao
  innovation: Designed for agents, with better tool calling and instruction following than Kanana 1.5 at a fraction of the active parameters; a new tokenizer covers six languages and is over 30% more efficient for Korean.
  pretraining architecture: Decoder, Mixture-of-Experts with Multi-head Latent Attention
  pretraining task: Causal language modeling
  fine-tuning task: Instruction and reasoning post-training
  tokenization: Vocabulary of 128,256
  number of parameters: 30B total, 3B activated
  maximum number of parameters (in million): 30000
  extension: kanana-2-30b-a3b base, instruct and thinking
  application: Agents, tool calling, Korean and multilingual chat
  has source code: https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct
  license: Kanana License
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### IQuest Research

- [IQuest-Coder-V1](https://arxiv.org/abs/2603.16733)

  ```yaml
  Title: IQuest-Coder-V1 Technical Report
  model family: IQuest-Coder
  date created: 2026-01-01
  organization: IQuest Research
  innovation: Code models trained on how software changes, using repository evolution and commit transitions rather than static files; the Loop variant runs its transformer blocks twice with shared parameters.
  pretraining architecture: Decoder; loop transformer in the Loop variant
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO)
  tokenization: Vocabulary of 76,800
  number of parameters: 7B, 14B, 40B
  maximum number of parameters (in million): 40000
  extension: IQuest-Coder-V1 Instruct, Thinking and Loop variants
  application: Software engineering, competitive programming, tool use
  has source code: https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct
  license: Modified MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### NorwAI

- [NorwAI LLMs](https://arxiv.org/abs/2601.03034)

  ```yaml
  Title: NorwAI's Large Language Models: Technical Report
  model family: NorLLM
  date created: 2026-01-06
  organization: NorwAI
  innovation: A family of models for Norwegian and other Scandinavian languages, some trained from scratch and others adapted from Mistral, Llama 2, Mixtral and Magistral with a tokenizer extended for Norwegian.
  pretraining architecture: Decoder; Mixture-of-Experts in the Mixtral-based model
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning, Reinforcement learning from human feedback (news summarization)
  training corpus: 25B to 88.45B tokens
  tokenization: SentencePiece, vocabulary of 64K to 158K
  number of parameters: 369M, 3B, 7B, 23B, 24B, 47B (8x7B)
  maximum number of parameters (in million): 47000
  hardware used: NVIDIA A100 and H100 GPUs
  hardware information: NorGPT-23B took 53.1K GPU hours.
  extension: NorGPT, NorLlama, NorwAI-Mistral, NorwAI-Llama2, NorwAI-Mixtral, NorwAI-Magistral
  application: Norwegian text generation, assistants, summarization
  has source code: https://huggingface.co/NorwAI/NorwAI-Mixtral-8x7B-instruct
  license: Available to Nordic organizations, companies and students for research and experimental use
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### SK Telecom

- [A.X K1](https://arxiv.org/abs/2601.09200)

  ```yaml
  Title: A.X K1 Technical Report
  model family: A.X
  date created: 2026-01-14
  organization: SK Telecom
  innovation: Trained from scratch with model and vocabulary size chosen by scaling laws under a fixed 75-day compute budget; the Think-Fusion recipe lets users switch one model between thinking and direct answers.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (DAPO with GSPO loss)
  training corpus: About 10T tokens
  optimizer: AdamW
  tokenization: Byte-level BPE, vocabulary of 163,840
  number of parameters: 519B total, 33B activated
  maximum number of parameters (in million): 519000
  hardware used: 1,024 to 1,536 NVIDIA H200 GPUs
  application: Korean and multilingual chat, reasoning, coding
  has source code: https://huggingface.co/skt/A.X-K1
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [A.X K2](https://arxiv.org/abs/2608.30181)

  ```yaml
  Title: A.X K2 Technical Report
  model family: A.X
  date created: 2026-08-31
  organization: SK Telecom
  innovation: Trained from scratch on fewer but better tokens than its predecessor A.X K1; introduces Sparse Gated Attention, which reads only 2,048 positions per query, and Gated Norm, which stabilises training and helps 4-bit serving.
  pretraining architecture: Decoder, Mixture-of-Experts with Sparse Gated Attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning
  training corpus: About 8.5T tokens in total, 8.2T of them in pre-training
  optimizer: AdamW
  tokenization: Byte-level BPE inherited from A.X K1
  number of parameters: 688B total, 33B activated
  maximum number of parameters (in million): 688000
  hardware used: 512 NVIDIA B200 GPUs
  hardware information: Pre-training took about 70 days.
  application: Agents, software engineering, mathematics, Korean
  has source code: https://huggingface.co/skt/A.X-K2
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### EuroLLM Project

- [EuroLLM-22B](https://arxiv.org/abs/2602.05879)

  ```yaml
  Title: EuroLLM-22B: Technical Report
  model family: EuroLLM
  date created: 2026-02-05
  organization: EuroLLM Project
  innovation: Trained from scratch to cover all 24 official European Union languages plus 11 more; the base and instruction-tuned models, multilingual web pre-training data and training code are all released.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling
  fine-tuning task: Instruction tuning (EuroBlocks datasets)
  training corpus: About 4T tokens in three phases
  tokenization: BPE, vocabulary of 128,000
  number of parameters: 22B
  maximum number of parameters (in million): 22000
  extension: EuroLLM-22B-Instruct
  application: Multilingual text generation, translation, instruction following
  has source code: https://huggingface.co/utter-project/EuroLLM-22B-2512
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Sarvam AI

- [Sarvam-105B](https://huggingface.co/sarvamai/sarvam-105b)

  ```yaml
  Title: Sarvam 30B and 105B (model card and blog post)
  model family: Sarvam
  date created: 2026-02-18
  organization: Sarvam AI
  innovation: Reasoning models trained from scratch in India with a focus on 22 Indian languages, supported by a tokenizer that encodes Indic scripts efficiently.
  pretraining architecture: Decoder, Mixture-of-Experts with Multi-head Latent Attention
  pretraining task: Causal language modeling
  fine-tuning task: Post-training for reasoning and agent tasks
  training corpus: 12T tokens (105B), 16T tokens (30B)
  number of parameters: 30B, 105B (10.3B activated)
  maximum number of parameters (in million): 105000
  extension: Sarvam-30B
  application: Indian languages, reasoning, coding, agent tasks
  has source code: https://huggingface.co/sarvamai/sarvam-105b, https://huggingface.co/sarvamai/sarvam-30b
  blog post: https://www.sarvam.ai/blogs/sarvam-30b-105b
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Maritaca AI

- [Sabiá-4](https://arxiv.org/abs/2603.10213)

  ```yaml
  Title: Sabiá-4 Technical Report
  model family: Sabiá
  date created: 2026-03-10
  organization: Maritaca AI
  innovation: Brazilian Portuguese models with a strong legal focus, built by continued pre-training on Portuguese and Brazilian legal text and extended to 128K tokens of context.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (continued pre-training of a general-purpose base model)
  fine-tuning task: Supervised fine-tuning, preference alignment
  training corpus: Portuguese and Brazilian legal corpora
  number of parameters: Not disclosed
  hardware used: Google Cloud TPU v5p and v6e
  extension: Sabiazinho-4
  application: Brazilian Portuguese dialogue, legal drafting, agent tasks
  license: Proprietary
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### AMALIA Project

- [AMALIA](https://arxiv.org/abs/2603.26511)

  ```yaml
  Title: AMALIA Technical Report: A Fully Open Source Large Language Model for European Portuguese
  model family: AMALIA
  date created: 2026-03-27
  organization: AMALIA Project
  innovation: A fully open model that prioritises European Portuguese, using more native data in mid-training and post-training, and released with new benchmarks for that variety of the language.
  pretraining architecture: Decoder
  pretraining task: Causal language modeling (modified final pre-training phase of EuroLLM-9B)
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  optimizer: AdamW
  number of parameters: 9B
  maximum number of parameters (in million): 9000
  hardware used: NVIDIA H100 GPUs
  hardware information: Extended pre-training took 80 hours on 256 GPUs; supervised fine-tuning took 76 hours on 64 GPUs.
  application: European Portuguese text generation and dialogue
  has source code: https://github.com/AMALIA-LLM/AMALIA, https://huggingface.co/amalia-llm/AMALIA-9B-1225-DPO
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Kuaishou

- [KAT-Coder-V2](https://arxiv.org/abs/2603.27703)

  ```yaml
  Title: KAT-Coder-V2 Technical Report
  model family: KAT-Coder
  date created: 2026-03-29
  organization: Kuaishou
  innovation: Trains five separate experts for software engineering, web coding, terminal use, web search and general tasks, then merges them into one agentic coding model through on-policy distillation.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (continued post-training of KAT-Coder-V1)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, on-policy distillation
  number of parameters: Not disclosed
  application: Agentic coding, web front ends, terminal tasks
  license: Proprietary
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### National Institute of Informatics

- [LLM-jp-4](https://arxiv.org/abs/2610.19331)

  ```yaml
  Title: LLM-jp-4 Technical Report
  model family: LLM-jp
  date created: 2026-04-03
  organization: National Institute of Informatics
  innovation: Japanese sovereign language models trained from scratch, with explicit published criteria for choosing training data, external models and software so that others can verify and reproduce the work.
  pretraining architecture: Decoder (dense 8B, Mixture-of-Experts 32B)
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization
  training corpus: About 12 trillion tokens (LLM-jp Corpus v4 and v4.1)
  optimizer: AdamW
  tokenization: SentencePiece Unigram, vocabulary of 196,608
  number of parameters: 8B, 32B (3B activated)
  maximum number of parameters (in million): 32000
  hardware used: NVIDIA H200 GPUs (ABCI)
  extension: LLM-jp-4 Thinking
  application: Japanese and English chat and reasoning
  has source code: https://huggingface.co/llm-jp/llm-jp-4-32b-a3b-thinking
  blog post: https://www.nii.ac.jp/en/news/release/2026/0403.html
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### HTX, and Mistral AI

- [Phoenix-VL 1.5 Medium](https://arxiv.org/abs/2605.10391)

  ```yaml
  Title: Phoenix-VL 1.5 Medium Technical Report
  model family: Phoenix-VL
  date created: 2026-05-11
  organization: HTX, Mistral AI
  innovation: A sovereign model for Singapore that shows a frontier multimodal model can be adapted deeply to local languages, law and culture with little loss of general ability.
  pretraining architecture: Decoder with vision encoder
  pretraining task: Causal language modeling over text and images (continued pre-training of Mistral Medium 3.1)
  fine-tuning task: Supervised fine-tuning, online Direct Preference Optimization
  training corpus: 1 trillion tokens of localised multimodal data, 250 billion tokens for long context, 22 billion tokens of post-training data
  tokenization: Tekken, vocabulary of 131,072
  number of parameters: 123B
  maximum number of parameters (in million): 123000
  hardware used: NVIDIA GB200 and H100 GPUs
  application: Public-sector assistants, Singapore legal and policy questions, multilingual chat
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Poolside

- [Laguna M.1 and XS.2](https://arxiv.org/abs/2605.27605)

  ```yaml
  Title: Laguna M.1/XS.2 Technical Report
  model family: Laguna
  date created: 2026-05-26
  organization: Poolside
  innovation: Two agentic coding models trained from scratch in an internal Model Factory, a versioned pipeline that links data, training, evaluation and inference into one repeatable process.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, agentic Reinforcement learning
  training corpus: More than 30T tokens of web, code and synthetic data
  optimizer: Muon
  tokenization: BPE
  number of parameters: 33.4B (3B activated, XS.2), 225.8B (23B activated, M.1)
  maximum number of parameters (in million): 225800
  hardware used: NVIDIA H200 GPUs
  extension: Laguna XS 2.1, Laguna S 2.1
  application: Agentic coding, long-horizon software engineering
  has source code: https://huggingface.co/poolside/Laguna-M.1, https://huggingface.co/poolside/Laguna-XS.2
  blog post: https://poolside.ai/blog/laguna-a-deeper-dive
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### JetBrains

- [Mellum 2](https://arxiv.org/abs/2605.31268)

  ```yaml
  Title: Mellum2 Technical Report
  model family: Mellum
  date created: 2026-05-29
  organization: JetBrains
  innovation: A compact Mixture-of-Experts model for software engineering that costs about as much per token as a 2.5B dense model, with a multi-token prediction head that doubles as a built-in draft model for speculative decoding.
  pretraining architecture: Decoder, Mixture-of-Experts with sliding-window attention
  pretraining task: Causal language modeling, multi-token prediction
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (RLVR)
  training corpus: About 10.6 trillion tokens, shifting from web data towards code and mathematics
  optimizer: Muon
  tokenization: Custom tokenizer, vocabulary of 98,304
  number of parameters: 12B total, 2.5B activated
  maximum number of parameters (in million): 12000
  hardware used: 256 NVIDIA H200 GPUs (32 nodes of 8)
  extension: Mellum 2 Instruct, Mellum 2 Thinking
  application: Code generation and editing, debugging, tool use, agentic coding
  has source code: https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Base
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Li Auto

- [Mach-Mind-4-Flash](https://arxiv.org/abs/2607.09375)

  ```yaml
  Title: Mach-Mind-4-Flash Technical Report
  model family: Mach-Mind
  date created: 2026-07-10
  organization: Li Auto
  innovation: Improves a compact model through post-training alone: separate experts for reasoning, general and agent tasks are fused by distillation, then reasoning chains are shortened by 19 to 46%.
  pretraining architecture: Decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (post-training of Qwen3.5-35B-A3B)
  fine-tuning task: Supervised fine-tuning, Reinforcement learning, multi-teacher on-policy distillation, Hybrid Median-length Policy Optimization
  number of parameters: 35B total, 3B activated
  maximum number of parameters (in million): 35000
  application: Agents, tool use, reasoning, instruction following
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Thinking Machines Lab

- [Inkling](https://huggingface.co/thinkingmachines/Inkling)

  ```yaml
  Title: Inkling (model card)
  model family: Inkling
  date created: 2026-07-15
  organization: Thinking Machines Lab
  innovation: The lab's first open-weight model: a general-purpose multimodal Mixture-of-Experts that takes text, images and audio through encoders projecting into one shared space, intended as a base for customisation.
  pretraining architecture: Decoder, sparse Mixture-of-Experts with hybrid local and global attention
  pretraining task: Causal language modeling over text, image and audio input
  number of parameters: 975B total, 41B activated
  maximum number of parameters (in million): 975000
  application: Agents, coding assistants, chat, multimodal understanding
  has source code: https://huggingface.co/thinkingmachines/Inkling, https://github.com/thinking-machines-lab/tinker-cookbook
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

- [Inkling 2](https://huggingface.co/thinkingmachines/Inkling-2-Small)

  ```yaml
  Title: Inkling 2 Small and Mini (model cards)
  model family: Inkling
  date created: 2026-11-05
  organization: Thinking Machines Lab
  innovation: Trained in 4-bit NVFP4 precision from pre-training through post-training, so the compact checkpoint is the native one; the Small version routes each token to 8 of 384 experts.
  pretraining architecture: Decoder, sparse Mixture-of-Experts with hybrid local and global attention and vision encoder
  pretraining task: Causal language modeling over text and images
  number of parameters: 594B total, 17B activated (Small), 26.4B total (Mini)
  maximum number of parameters (in million): 594000
  extension: Inkling 2 Small, Inkling 2 Mini
  application: Agents, coding assistants, chat, image understanding
  has source code: https://huggingface.co/thinkingmachines/Inkling-2-Small, https://huggingface.co/thinkingmachines/Inkling-2-Mini
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Motif Technologies

- [Motif 3](https://arxiv.org/abs/2608.09119)

  ```yaml
  Title: Motif 3: Technical Report
  model family: Motif
  date created: 2026-08-10
  organization: Motif Technologies
  innovation: Introduces Grouped Differential Latent Attention, which joins differential attention with compressed key-value states, and very fine-grained routing that selects 8 of 384 experts for each token.
  pretraining architecture: Decoder, Mixture-of-Experts with Grouped Differential Latent Attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Reinforcement learning (GRPO), multi-teacher on-policy distillation
  training corpus: About 12.5 trillion tokens
  optimizer: Muon
  tokenization: SuperBPE, vocabulary of about 220K
  number of parameters: 314B total, 13.2B activated
  maximum number of parameters (in million): 314000
  hardware used: NVIDIA B200 GPUs
  application: Reasoning, coding, tool use, Korean and English text generation
  has source code: https://huggingface.co/Motif-Technologies/Motif-3
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### Writer

- [Palmyra x6](https://arxiv.org/abs/2608.16620)

  ```yaml
  Title: Palmyra x6 Technical Report: An Agentic, Tool-Use Model Post-Trained via Anchored Supervised Fine-Tuning
  model family: Palmyra
  date created: 2026-08-17
  organization: Writer
  innovation: Adds agent skills to an open base model with a small set of synthetic trajectories and an anchored fine-tuning objective that keeps the model from losing the abilities it already had.
  pretraining architecture: Decoder, Mixture-of-Experts with Multi-head Latent Attention and sparse attention
  pretraining task: Causal language modeling (post-training of an open GLM-5-family base model)
  fine-tuning task: Anchored supervised fine-tuning
  training corpus: Synthetic agentic and tool-use trajectories
  optimizer: Muon, Adam
  number of parameters: 744B total, 40B activated
  maximum number of parameters (in million): 744000
  hardware used: NVIDIA H200 GPUs
  hardware information: The production run used 64 GPUs.
  application: Enterprise agents, tool calling, multi-step planning
  license: Writer commercial license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### AMD

- [Instella-MoE](https://arxiv.org/abs/2609.00791)

  ```yaml
  Title: Instella-MoE Technical Report
  model family: Instella
  date created: 2026-09-01
  organization: AMD
  innovation: A fully open Mixture-of-Experts model trained from scratch on AMD Instinct GPUs, with Gated Multi-head Latent Attention and FarSkip-Collective connectivity; weights, configurations, data mixtures and code are released for every training stage.
  pretraining architecture: Decoder, Mixture-of-Experts with Gated Multi-head Latent Attention
  pretraining task: Causal language modeling
  fine-tuning task: Supervised fine-tuning, Direct Preference Optimization, Reinforcement learning, multi-teacher on-policy distillation
  training corpus: 7.1T tokens of open data for pre-training, plus 100B tokens of mid-training
  optimizer: AdamW
  tokenization: DeepSeek-V3 tokenizer, vocabulary of 128,896
  number of parameters: 16B total, 2.8B activated
  maximum number of parameters (in million): 16000
  hardware used: AMD Instinct MI300X and MI325X GPUs
  extension: Instella-MoE Think
  application: Reasoning, mathematics, coding, chat
  has source code: https://huggingface.co/amd/Instella-MoE-16B-A3B-SFT
  license: Research-only RAIL license
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------
#### AI Singapore

- [SEA-LION v4.8](https://arxiv.org/abs/2609.18310)

  ```yaml
  Title: SEA-LION-v4.8: A Technical Report
  model family: SEA-LION
  date created: 2026-09-16
  organization: AI Singapore
  innovation: Adapts NVIDIA's Nemotron 3 models to Southeast Asian languages through continued pre-training and online on-policy distillation, raising the 120B model's score on the SEA-HELM benchmark from 49.30 to 63.44.
  pretraining architecture: Hybrid Mamba-Transformer decoder, Mixture-of-Experts
  pretraining task: Causal language modeling (continued pre-training of Nemotron 3)
  fine-tuning task: Supervised fine-tuning, online on-policy distillation
  training corpus: 150B additional tokens (30B model) and 33.5B additional tokens (120B model)
  optimizer: AdamW
  tokenization: Nemotron 3 tokenizer, unchanged
  number of parameters: 30B (3B activated), 120B (12B activated)
  maximum number of parameters (in million): 120000
  hardware used: 32 NVIDIA H200 GPUs
  hardware information: Continued pre-training took 114 hours (30B) and 187 hours (120B).
  application: Southeast Asian language chat, translation, reasoning
  has source code: https://huggingface.co/aisingapore/Nemotron-SEA-LION-v4.8-120B-A12B
  license: Open, MIT license
  research problem: Large Language Models (LLMs), transformer model, state space model
  ```

----------------------------------------
#### Shanghai Innovation Institute

- [Nex N3-266B-Base](https://arxiv.org/abs/2612.19608)

  ```yaml
  Title: Nex N3-266B-Base Technical Report: Scaling Human Supervision to the Full Pre-training Corpus
  model family: Nex
  date created: 2026-12-12
  organization: Shanghai Innovation Institute
  innovation: An open base model for others to fine-tune, whose training data comes from pipelines that agents test against quality standards written by researchers and rebuild when they fail; 514B tokens of that data are released.
  pretraining architecture: Decoder, Mixture-of-Experts with learned-indexer sparse attention (based on DeepSeek-V4-Flash)
  pretraining task: Causal language modeling
  training corpus: 15.8T tokens
  optimizer: Muon
  tokenization: Vocabulary of 129,280
  number of parameters: 266B total, 13.8B activated
  maximum number of parameters (in million): 266000
  hardware information: Pre-training took two months.
  extension: Nex-N3-266B-Phase3
  application: Base for further post-training, coding and general agents, research on pre-training data
  has source code: https://github.com/sii-nex/Nex-N3-266B-Base, https://huggingface.co/nex-agi/Nex-N3-266B-Base
  license: Open, Apache 2.0
  research problem: Large Language Models (LLMs), transformer model
  ```

----------------------------------------

## How to Contribute

This list covers **large language models** themselves; apps, tools, agents and services built on top of LLMs are out of scope.

There are two ways to contribute:

- **Open an issue:** use the [Suggest a new LLM](https://github.com/jd-coderepos/awesome-llms/issues/new?template=new-llm.yml) form, which asks for each property below, and a maintainer will add the entry.
- **Open a pull request:** follow the guidelines below. The pull request description opens with a short checklist to complete.

#### Guidelines

1. If you would like to add a new language model, you can just click on the small edit button in the top-right corner of the README file (see below).

![plot](./img/edit-modal.png)

2. Add the `language model` under an `organization`. If an `organization` does not exist, introduce it.

3. Add the `language model` name as a new bullet point.

4. Beneath it, add values for the following properties for as many as known.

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
