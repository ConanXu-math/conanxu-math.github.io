---
title: "大语言模型在线推理的端到端数据流"
description: "沿着「解释梯度下降算法」这条请求，讲清硬件与部署、CPU 指令、GPU 调度和 KV Cache，并提供可播放的端到端流程图。"
date: 2026-11-29 00:00:00 +0800
lang: zh-CN
permalink: /blog/llm-inference-data-flow/
categories: [AI 与工具]
tags: [大模型推理, vLLM, GPU]
math: true
mermaid: true
toc: true
---

「解释梯度下降算法」占 24 个 UTF-8 字节。用 Qwen2.5-7B-Instruct 的聊天模板处理后，模型收到 34 个 Token。为了把其中一个 Token 装进 GPU 批次，CPU 要从主存数组取出整数，再把整数和序列位置分别写到两个缓冲区。这个动作可以一路追到 AArch64 的 `LDR` 和 `STR` 指令。

本文以一张通过 PCIe 连接主机的 NVIDIA GPU 为例。推理执行参考 vLLM V1 0.17.1 的输入准备代码。Tokenizer 的输出来自本地运行，CPU 指令来自本机 Apple clang 编译的一段 C 代码。正文的伪代码用 Python 风格写出各步骤读入、写出和复用的数据。 [查看硬件内部数据流](#hardware-flow) · [播放端到端流程图](#end-to-end)

<link rel="stylesheet" href="{{ '/assets/css/llm-inference-flow.css' | relative_url }}?v={{ site.time | date: '%s' }}">
<script type="module" src="{{ '/assets/js/llm-inference-flow.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>

## 一、底层硬件与运行环境

### 1.1 系统分层架构

客户端把请求发给 API Server，推理引擎负责聊天模板、分词、调度和前向计算。CPU 上的服务进程通过操作系统收发网络数据、读模型文件，通过 CUDA Runtime 和 Driver 申请设备内存、提交复制和计算。GPU 执行 Tensor 运算。SSD、主存和显存分别为文件、服务状态和 GPU 运算提供空间。

以下演示从模型加载开始。蓝色标记跟踪「解释」对应的 Token ID `104136`。每次读取、写入或复制时，标记移动到接收这份数据的位置。CPU 指令和数组字节采用本机编译与运行的结果，缓存访问和设备传输按典型路径示意。 [CPU 指令示例](#cpu-instructions)

{% include llm-inference-hardware.html %}

### 1.2 硬件职责

| 硬件 | 这条请求用它做什么 |
|---|---|
| CPU | 解析 HTTP 和 JSON，运行 Tokenizer 和 Scheduler，填写批次输入，提交 CUDA 操作 |
| 主存（RAM） | 保存请求字节、整数 Token、队列、块表和主机端批次缓冲区 |
| GPU | 执行 Embedding、矩阵乘法、Attention、MLP 和采样 |
| GPU 显存（例如 HBM） | 保存常驻权重、KV Cache、临时 Tensor 和工作区 |
| SSD | 持久保存模型权重、模型和 Tokenizer 配置 |

### 1.3 模型权重占用

一个有 70 亿个参数的模型，每个 BF16 参数用 2 字节，权重约占 $$7\times10^9\times2=14\,\mathrm{GB}$$。本文用的 Qwen2.5-7B-Instruct 有约 76.1 亿个参数，按同样方式估算约为 15.22 GB。显存预算还要给 KV Cache、临时激活值和 CUDA 工作区留出空间。 [Qwen2.5-7B-Instruct 模型说明](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

### 1.4 GPU 执行矩阵计算

以 $$Y=XW$$ 为例，$$X$$ 是输入 Tensor，$$W$$ 是模型权重，$$Y$$ 是输出。推理引擎准备 Tensor 的地址、形状等参数，CPU 通过 CUDA 提交 Kernel，CUDA Driver 将任务交给设备。GPU 把 Kernel 的线程块分配给可用的 SM（流式多处理器）。一个线程块中的线程在同一个 SM 上协作完成一部分计算。 [CUDA 的线程块与执行模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

Kernel 可以经由 L2 缓存读取显存中的矩阵分块，用片上共享内存和寄存器保存正在参与计算的数据。需要交给后续 Kernel 的输出可以写回显存。Kernel Fusion 把一些可连续执行的运算合在一起，使部分中间结果留在片上，也可省去单独提交 Kernel 的开销。 [CUDA 的内存空间](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#gpu-device-memory-spaces)

按输出分块看，每个线程块负责计算 `Y` 的一个分块。它沿输入特征维度逐块读取数据，最后写回累加结果。

```python
def gpu_block(row_tile, col_tile):
    acc = zeros_in_registers(row_tile, col_tile)
    for feature_tile in input_feature_tiles:
        x = load_to_shared(X[row_tile, feature_tile])
        w = load_to_shared(W[feature_tile, col_tile])
        sync_threads()
        acc += matmul_tile(x, w)
        sync_threads()  # 下一轮可以覆盖共享内存中的分块
    Y[row_tile, col_tile] = acc
```

## 二、模型部署阶段的数据流程

### 2.1 模型文件组成

| 文件 | 加载时用来做什么 |
|---|---|
| `config.json` | 描述模型类型、层数、隐藏维度、Attention Heads、KV Heads、词表大小和位置长度配置 |
| `tokenizer.json` | 保存归一化、切分、词表和合并规则等 Tokenizer 数据 |
| `tokenizer_config.json` | 保存聊天模板、特殊 Token 等 Tokenizer 配置 |
| `model.safetensors.index.json` | 记录各权重 Tensor 位于哪个文件 |
| `model-00001-of-00004.safetensors` 至 `model-00004-of-00004.safetensors` | 保存四个分片中的权重 Tensor |

这组文件在服务接到「解释梯度下降算法」之前就准备好。模型结构由 `config.json` 确定，输入里的 34 个 Token 则由 Tokenizer 文件及聊天模板确定。 [Qwen 的模型文件](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main)

### 2.2 模型部署流程

1. **建立模型。** CPU 读取配置，实例化模型各层，初始化用于执行的设备和 CUDA 环境。
2. **加载权重。** 加载器定位权重分片，并用 safetensors 库取得 Tensor。以文件内存映射为例，所需文件页进入主机页缓存，推理引擎将权重数据复制到 GPU 显存。SSD 上的文件仍供下次启动读取。
3. **初始化服务。** 推理引擎准备计算缓冲区和显存中的 KV Cache 块池，并在主存中建立块池的管理信息、Scheduler 和请求队列。API Server 开始接受请求。

权重进入显存后，引擎根据模型和可用显存准备缓存块池，再把批次缓冲区交给调度流程使用。

```python
config = read_json(model_dir / "config.json")
tokenizer = load_tokenizer(model_dir)
weight_files = read_json(model_dir / "model.safetensors.index.json")["weight_map"]
model = create_model(config, device="cuda")

for name, shard in weight_files.items():
    host_tensor = read_safetensors(model_dir / shard, name)
    model.weights[name] = copy_to_gpu(host_tensor)

kv_pool = reserve_gpu_cache_blocks(model)
batch_buffers = prepare_input_buffers(model)
scheduler = Scheduler(kv_pool, batch_buffers)
serve_http(model, tokenizer, scheduler)
```

### 2.3 多 GPU 部署

| 方法 | GPU 之间的分工 |
|---|---|
| Tensor Parallelism | 把一层中的权重和矩阵计算分给多张 GPU，各卡在适当位置交换或归并结果 |
| Pipeline Parallelism | 把不同 Transformer 层分给不同 GPU 组，组间传递当前批次的激活值 |
| Data Parallelism | 运行多个模型副本，让各副本接收不同请求并管理自己的批次 |

多卡计算可以通过 NCCL 做 All-Reduce、All-Gather 等集合通信。权重和缓存怎样分布由部署方式确定，以下继续跟踪单卡上的请求 A。 [NVIDIA NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)

## 三、用户调用模型时的数据流程

### 3.1 客户端发送 HTTP 请求

下面用 OpenAI Python 客户端调用 vLLM 的兼容接口。假设服务已经在本机 `8000` 端口部署了这个模型，`EMPTY` 是示例的 API Key 占位值。 [vLLM 的 Chat Completions 接口](https://docs.vllm.ai/en/v0.17.1/serving/openai_compatible_server/)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
messages = [{"role": "user", "content": "解释梯度下降算法"}]
reply = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=messages,
)
print(reply.choices[0].message.content)
```

客户端将参数序列化成 JSON，经 `POST /v1/chat/completions` 发送。流式调用时，请求体可以取下面的形式。

```json
{
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "messages": [{"role": "user", "content": "解释梯度下降算法"}],
  "stream": true
}
```

按 UTF-8 直接写入中文时，`content` 的 8 个字依次占用下面 24 个字节。每组对应一个字，`E8 A7 A3` 对应「解」。

```text
E8 A7 A3  E9 87 8A  E6 A2 AF  E5 BA A6  E4 B8 8B  E9 99 8D  E7 AE 97  E6 B3 95
```

远程请求到达 Linux 服务器时，网卡可用 DMA 把数据写入驱动准备的主存缓冲区。内核处理 TCP，将按序到达的字节交给套接字的接收队列。应用用套接字读取接口把数据收进用户进程，HTTP 和 JSON 库再解析头部、请求体以及 `role` 和 `content`。本机地址的请求走操作系统的回环接口。对外提供 HTTPS 时，TLS 终止处先解密，请求也可能经过负载均衡、反向代理、鉴权、限流和路由。 [Linux 的 DMA 映射](https://docs.kernel.org/core-api/dma-api-howto.html)

### 3.2 Chat Template 与 Tokenization

CPU 先用 Qwen 的 Chat Template 加入默认系统消息、角色标记、消息边界和助手开头，再调用 Tokenizer。这个 Tokenizer 对文本做 NFC 归一化，经过正则切分和 ByteLevel 处理，按 BPE 合并规则查出 Token ID。特殊标记也有自己的 ID。本文用官方 Tokenizer 本地编码了这一轮消息。 [Qwen 的聊天模板配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/tokenizer_config.json) · [Transformers 的聊天模板说明](https://huggingface.co/docs/transformers/en/chat_templating)

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
解释梯度下降算法<|im_end|>
<|im_start|>assistant
```

包括这段文本最后的换行，传给模型的 `input_ids` 一共有 34 项。

```text
[151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13,
 1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 104136,
 100546, 26381, 102008, 107018, 151645, 198, 151644, 77091, 198]
```

| 原文片段 | 该 Token 在完整序列中的下标 | Token ID |
|---|---:|---:|
| 解释 | 24 | 104136 |
| 梯 | 25 | 100546 |
| 度 | 26 | 26381 |
| 下降 | 27 | 102008 |
| 算法 | 28 | 107018 |

后续会跟踪第一个用户 Token `104136`。序列位置从 `0` 开始，所以它是整串输入的第 25 项。这个整数在 `int32` 数组里占 4 字节，在本机按小端顺序存放为 `C8 96 01 00`。

这段调用沿用上面的 `messages`，输出序列长度、下标 `24` 的 Token ID 和解码后的文字。

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
input_ids = tokenizer(text, add_special_tokens=False).input_ids
print(len(input_ids), input_ids[24], tokenizer.decode(input_ids[24:25]))
# 34 104136 解释
```

### 3.3 Scheduler 请求调度

Scheduler 在 CPU 上维护等待队列、生成进度和缓存块的使用情况。每一轮先选请求，再决定各请求要计算的 Token 位置数，并为这些位置分配显存块。上限来自本轮 Token 预算、允许执行的序列数以及可用缓存块。

假设请求 A「解释梯度下降算法」已经产生首个输出 `y₁`。此时另一个请求 B 到达，有 10 个输入 Token 等待处理。给每轮 8 个待计算位置，且缓存块充足。启用 Chunked Prefill 时，vLLM 可以先安排 A 的 Decode，再用剩余预算计算 B 的一部分输入。 [vLLM 的 Chunked Prefill 说明](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)

| GPU 批次 | 请求 A 的 Decode | 请求 B 的 Prefill | 本轮计算的位置数 |
|---|---|---|---:|
| 第一轮 | 输入 `y₁`，得到 `y₂` | 计算前 7 个输入位置 | 8 |
| 第二轮 | 输入 `y₂`，得到 `y₃` | 计算余下 3 个位置，再采样首个输出 | 4 |

`b_cursor` 记录 B 已完成 Prefill 的位置数。第一轮处理位置 `0–6`，第二轮从 `7` 接着计算。

```python
b_cursor = 0
a_token = y1
for a_position in (34, 35):
    a_ids = [a_token]
    b_budget = 8 - len(a_ids)
    b_ids = B.prompt_ids[b_cursor : b_cursor + b_budget]
    batch = [(A, a_position, a_ids), (B, b_cursor, b_ids)]
    a_token = run_batch(batch).sampled_ids[A]
    b_cursor += len(b_ids)  # 两轮后依次到达 7 和 10
```

Continuous Batching 在每轮重新组织批次。A 和 B 都推进时，它们共用这张卡上的权重，各自保存自己的 Token 序列、生成状态和 KV Cache。请求完成后会退出批次，队列中的新请求可以接着加入。

### 3.4 CPU 装填批次输入

回到请求 A 做 Prefill 时，CPU 要把这轮安排的输入位置装进批次。vLLM V1 0.17.1 的 `GPUModelRunner._prepare_inputs` 会把每条请求这轮要计算的位置转换成数组下标。在常规路径上，它通过 `torch.index_select` 从 CPU 上的 Token 数组取值，写入本轮连续的 `input_ids` 缓冲区。位置会写入 `positions` 缓冲区，两者分别使用 `int32` 和 `int64`。Attention 还需要每条请求在批次里的起始位置、序列长度、块表和缓存槽号。若一轮推进 8 个位置，ID 和位置这两份数组的有效内容合计为 $$8(4+8)=96$$ 字节，其余元数据另计。 [vLLM 的 GPUModelRunner 源码](https://docs.vllm.ai/en/v0.17.1/api/vllm/v1/worker/gpu_model_runner/)

把调度结果展开成一串「请求、序列位置」，CPU 就能填入三组并排的数组。`slot_mapping` 保存显存缓存槽号，计算方法在第 4.6 节展开。

```python
for slot, (request, position) in enumerate(scheduled_positions):
    host.input_ids[slot] = request.token_ids[position]  # int32
    host.positions[slot] = position                    # int64
    host.slot_mapping[slot] = locate_slot(position, request.block_ids, block_size)
```

#### 从 C 代码到 CPU 指令
{: #cpu-instructions}

Python 解释器执行服务中的 Python 字节码，`torch.index_select` 再由 PyTorch 调用编译好的 CPU 算子。下面用一个可以单独编译的 C 函数观察取值和写入。输入采用刚才的 34 个 IDs，取下标 `24` 的 `104136`。演示选定批次下标 `2`，把该 ID 和序列位置 `24` 写入两个缓冲区对应的位置。

```c
#include <stdint.h>

void write_batch_slot(const int32_t *request_tokens, uint32_t request_index,
                      int32_t *batch_tokens, uint32_t batch_index,
                      int64_t *batch_positions, int64_t position) {
    batch_tokens[batch_index] = request_tokens[request_index];
    batch_positions[batch_index] = position;
}
```

本机用 Apple clang 21.0.0 编译这段代码。Clang 把 C 转为中间表示，优化并为 AArch64 选择指令，随后汇编成目标文件。`objdump` 同时读出机器指令和对应的汇编。 [Arm 的 A64 指令概览](https://developer.arm.com/-/media/Files/pdf/graphics-and-multimedia/ARMv8_InstructionSetOverview.pdf)

```sh
clang -O2 -arch arm64 -c batch_slot.c -o batch_slot.o
objdump -d batch_slot.o
objdump -s -j __text batch_slot.o
```

| 函数内字节位置 | 32 位指令字 | 文件中的字节顺序 | 反汇编 |
|---:|---|---|---|
| `0x0` | `b8615808` | `08 58 61 B8` | `ldr w8, [x0, w1, uxtw #2]` |
| `0x4` | `b8235848` | `48 58 23 B8` | `str w8, [x2, w3, uxtw #2]` |
| `0x8` | `f8235885` | `85 58 23 F8` | `str x5, [x4, w3, uxtw #3]` |
| `0xc` | `d65f03c0` | `C0 03 5F D6` | `ret` |

进入函数时，调用方按 AArch64 约定用寄存器传入参数。`x0` 保存请求 Token 数组的首地址，`w1` 是 `24`，`x2` 保存批次 Token 缓冲区首地址，`w3` 是 `2`，`x4` 保存批次位置缓冲区首地址，`x5` 是序列位置 `24`。 [Arm 的 AArch64 过程调用标准](https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst)

第一条 `LDR` 的 `size` 位 `31–30` 为 `10`，指定读取 32 位。`Rm` 位 `20–16` 为 `00001`，对应索引寄存器 `w1`。`option` 位 `15–13` 为 `010`，表示把 `w1` 零扩展为 64 位。`S` 位 `12` 为 `1`，按元素大小左移 2 位。`Rn` 和 `Rt` 分别指定基址 `x0` 和目标 `w8`。

1. **取指与解码。** 程序计数器指向 `LDR` 的虚拟地址，CPU 前端取到指令字。指令缓存命中时，指令从片上缓存提供。译码后，执行单元用寄存器中的值计算访问地址 `x0 + 24 × 4 = x0 + 96`。
2. **读取四个字节。** `x0 + 96` 是进程的虚拟地址。CPU 的内存管理单元用数据侧 TLB 缓存地址映射，TLB 未命中时查页表。读取可以命中 L1 数据缓存，必要时再访问更低层缓存或主存。四个字节 `C8 96 01 00` 按小端组成 `0x000196C8`，也就是 `104136`，写进 `w8`。
3. **写入两个数组。** 第一条 `STR` 把 `w8` 的 4 字节写到 `x2 + 2 × 4`。第二条 `STR` 把 `x5` 的 8 字节写到 `x4 + 2 × 8`。写入通常先经过 CPU 的存储缓冲和缓存系统。`RET` 使用链接寄存器 `x30` 中的返回地址继续执行调用方的指令。

把目标文件链接进小程序并运行，读回的 `batch_tokens[2]` 为 `104136`，字节是 `C8 96 01 00`。`batch_positions[2]` 为 `24`，字节是 `18 00 00 00 00 00 00 00`。指令的四个字节决定 CPU 要做什么，数组中的四个字节则是 `LDR` 和 `STR` 这次处理的数据。

### 3.5 主存数据经 PCIe 进入显存

模型执行进程准备好输入后，在 CUDA Stream 上提交从主机到设备的复制。在使用页锁定主存的路径上，主机缓冲区的页保持可供设备访问。GPU 的复制引擎经 PCIe 搬运数据，目的地是显存中的输入缓冲区。页锁定使设备可以用 DMA 访问这些页，设备地址的映射由驱动负责。同一个 Stream 上，使用这些数据的 Kernel 在复制完成后执行。主机如果要提前复用源缓冲区，需要确认相应复制已完成。 [CUDA 的复制同步规则](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html) · [CUDA 的 Stream 执行顺序](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)

这次跨 PCIe 的是本轮新准备的数据，包括 Token IDs、位置和 Attention 所需的索引。模型权重和已计算的 Key、Value 由显存里的张量供后续 Kernel 读取。在 vLLM 的异步调度路径里，上一轮刚采样的部分 ID 也可以直接在 GPU 上进入下一轮输入。 [vLLM 的 GPUModelRunner 源码](https://docs.vllm.ai/en/v0.17.1/api/vllm/v1/worker/gpu_model_runner/)

复制事件记录在前向计算之前。主机可以用这个事件判断何时复用输入缓冲区。

```python
with use_stream(stream):
    copy_async(device.input_ids, host.input_ids)
    copy_async(device.positions, host.positions)
    copy_async(device.attention_metadata, host.attention_metadata)
    copy_finished = record_event(stream)
    launch_forward(device, kv_cache)

wait_until_complete(copy_finished)  # 主机重用这批输入缓冲区前确认复制完成
reuse_host_input_buffers(host)
```

## 四、GPU 内部的 Transformer 推理过程

### 4.1 Embedding

GPU 用 `input_ids` 从显存中的 Embedding 权重表取行。例如，`104136` 选第 `104136` 行，得到长度为 3584 的向量。这一行的 BF16 数据量是 7168 字节，从该权重行的首地址开始读取。34 个输入位置对应 34 行，得到形状为 $$34\times3584$$ 的输入张量。用等长批次表示时，Embedding 的输出可写成 $$X\in\mathbb{R}^{B\times L\times d}$$。vLLM 可以把不同请求本轮的 Token 排在一份连续数组中，并用 Attention 元数据标出各自的范围。 [Qwen 的模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json)

```python
hidden = empty((len(input_ids), 3584), dtype=bf16)
for position, token_id in enumerate(input_ids):
    hidden[position] = embedding_weight[token_id]
# 本例 hidden[24] 来自 embedding_weight[104136]
```

### 4.2 Attention 计算

设 $$X$$ 是当前层的输入。用矩阵乘法表示，Query、Key 和 Value 的三个投影分别是 $$XW_Q$$、$$XW_K$$ 和 $$XW_V$$。Qwen 的投影还会加上各自的可训练常数向量。对于 34 个输入位置，一层中 Q 的形状为 $$34\times28\times128$$，K 和 V 各为 $$34\times4\times128$$。每 7 个 Query Heads 共用一组 Key 和 Value，模型还会按序列位置对 Q 和 K 应用 RoPE。

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

这个公式按单个 Query Head 计算。这里 $$d_k=128$$，$$M$$ 是限制未来位置访问的因果遮罩。对于 Qwen 的分组，Query Head 下标 `q_head // 7` 对应它使用的 KV Head。

```python
context = empty((34, 28, 128))
for q_head in range(28):
    kv_head = q_head // 7
    scores = Q[:, q_head, :] @ K[:, kv_head, :].T / sqrt(128)
    attention = softmax(scores + causal_mask, axis=-1)
    context[:, q_head, :] = attention @ V[:, kv_head, :]
```

每层还会执行 RMSNorm、Attention 输出投影、MLP 和残差加法。经过最后一层，模型把要预测下一个 Token 的位置投影到词表维度，得到 Logits。 [Qwen2.5 的模型结构说明](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

### 4.3 Prefill

Prefill 处理「解释梯度下降算法」对应的整个输入序列。多个位置可以并行计算，较长输入也可以分成几轮。各层在计算 Attention 时把 Key 和 Value 写入各自的缓存。输入全部处理完毕后，这条请求的 KV Cache 里有 **34 个已写入的位置**。最后一个输入位置输出的 Logits 用来选择首个回答 Token `y₁`。 [nanoVLM 的 Prefill 与 Decode 循环](https://huggingface.co/blog/kv-cache#3-prefill-vs-decode-in-the-generation-loop)

这里的 `forward` 会在各层写入本轮位置的 K 和 V，同时按 Attention 所需范围读取已写入的缓存。完整 Prefill 可以表示为一次处理位置 `0` 到 `33` 的调用。

```python
def prefill(input_ids, cache):
    positions = range(len(input_ids))
    cache.reserve_positions(positions)
    hidden = forward(input_ids, positions, cache)
    return sample(lm_head(hidden[-1]))

y1 = prefill(input_ids, request_cache)  # 缓存已有 34 个输入位置
```

### 4.4 Sampling

Logits 给词表中每个候选一个分数。设 $$z_i$$ 是第 $$i$$ 个候选的分数，温度 $$T>0$$ 时，Softmax 将它转换为采样所需的概率。

$$
p_i=\frac{\exp(z_i/T)}{\sum_{j=1}^{V}\exp(z_j/T)}.
$$

Greedy Decoding 取分数最高的候选。Top-k 只在分数最高的 k 项中采样，Top-p 则按概率从大到小选到累计概率达到阈值，再从留下的候选中采样。Prefill 结束时选出的 `y₁` 已经可以交给输出处理，它的 Key 和 Value 会在它参加下一轮前向计算时写入。

采样的配置来自请求，代码里记为 `sampling`。这段伪代码先限制候选数，再限制累计概率，最后把保留的概率重新归一化。

```python
def sample(logits):
    temperature, top_k, top_p = sampling.temperature, sampling.top_k, sampling.top_p
    if temperature == 0:
        return argmax(logits)
    scores = logits / temperature
    if top_k is not None:
        scores = keep_top_k_scores(scores, top_k)
    probs = softmax(scores)
    if top_p is not None:
        probs = keep_top_p_probs(probs, top_p)
    return categorical_sample(probs / probs.sum())
```

### 4.5 Decode

第一轮 Decode 把 `y₁` 送回模型，位置是 `34`。每层读取此前 34 个位置的 Key 和 Value，同时计算并写入 `y₁` 自己的 Key 和 Value，供当前 Attention 和后续轮次使用。完成前向计算后采样得到 `y₂`。第二轮再以 `y₂` 为输入，从包含 `y₁` 的缓存继续生成。 [Transformers 的 KV Cache 说明](https://huggingface.co/docs/transformers/en/cache_explanation)

| 本轮 | 模型输入 | 本轮写入 KV Cache | 已写入的位置总数 | 本轮采样 |
|---|---|---|---:|---|
| Prefill 完成 | 34 个输入 Token | 位置 `0–33` | 34 | `y₁` |
| 第一轮 Decode | `y₁` | 位置 `34` | 35 | `y₂` |
| 第二轮 Decode | `y₂` | 位置 `35` | 36 | `y₃` |

本例中，请求 A 每轮 Decode 推进一个位置。传入 `y₁` 后，前向计算写入位置 `34` 的 K 和 V，采样才得到 `y₂`。

```python
def decode_one(token_id, position, cache):
    cache.reserve_positions([position])
    hidden = forward([token_id], [position], cache)
    return sample(lm_head(hidden[-1]))

y2 = decode_one(y1, 34, request_cache)
y3 = decode_one(y2, 35, request_cache)
```

这一循环持续到模型采样出结束 Token、达到最大输出长度或命中其他停止规则。缓存的增长由已经送入前向计算的 Token 决定。

### 4.6 KV Cache

调度器通过块表为每条请求记录物理块编号。假设单卡配置中每块有 16 个 Token 位置，请求 A 的前三个块编号为 `[42, 107, 205]`。要保存下标 `24` 的「解释」，CPU 用 `24 // 16 = 1` 查到块 `107`，再用 `24 % 16 = 8` 找到块内位置。传给 GPU 的槽号是 `107 × 16 + 8 = 1720`。第一轮 Decode 的位置 `34` 用块 `205` 的第 `2` 个槽，槽号为 `3282`。GPU Kernel 再依据当前层的缓存布局，用这个槽号定位要写入的 Key 和 Value。 [vLLM 的块表与槽号计算](https://docs.vllm.ai/en/v0.17.1/api/vllm/v1/worker/block_table/)

```python
def locate_slot(position, block_ids, block_size):
    logical_block, index_in_block = divmod(position, block_size)
    physical_block = block_ids[logical_block]
    return physical_block * block_size + index_in_block

block_ids = [42, 107, 205]
print(locate_slot(24, block_ids, 16))  # 1720
print(locate_slot(34, block_ids, 16))  # 3282
```

设模型有 $$L_{\mathrm{layers}}$$ 层，缓存了 $$L_{\mathrm{tokens}}$$ 个位置，每层有 $$H_{\mathrm{kv}}$$ 个 KV Heads，维度为 $$D_{\mathrm{head}}$$，每个元素占 $$S$$ 字节。单条请求保存的 K、V 数据量约为

$$
M_{\mathrm{KV}}=2L_{\mathrm{layers}}L_{\mathrm{tokens}}H_{\mathrm{kv}}D_{\mathrm{head}}S.
$$

Qwen2.5-7B-Instruct 有 28 层、4 个 KV Heads，每个 Head 128 维。BF16 下，每个位置的 K 和 V 合计 57,344 字节，即 56 KiB。34 个位置约占 1.86 MiB，4,096 个位置约占 224 MiB。这里计算的是有效 K、V 数据量。显存块池按整块分配，模型会给块内剩余位置和运行时工作区留出空间。请求结束后，管理器释放对应的块引用，空闲块可以再次分配，满足前缀缓存条件的块也可以供后续请求使用。 [vLLM 的缓存块分配与回收](https://docs.vllm.ai/en/stable/design/prefix_caching/#operations)

## 五、推理结果返回客户端

### 5.1 Detokenization

采样得到的 Token IDs 可以复制回主机。服务端用 Tokenizer 解码这些整数，持续积累能返回的文本。有时几个 Token 才能组成可以显示的一段文字。`y₁`、`y₂` 等记号表示生成顺序，图里的「梯度下降沿梯度的反方向更新参数」用于演示客户端如何接收和显示回答。

增量解码器保存已读入的 Token。每次有新的可显示文本，服务端就能发出一条包含文本的 SSE 事件。

```python
def send_sample(token_id):
    new_text = detokenizer.push(token_id)
    if new_text:
        send_sse({"choices": [{"delta": {"content": new_text}}]})
```

### 5.2 普通 HTTP 响应

省略 `stream` 或传入 `stream: false` 时，服务端等这一轮生成结束，把完整的回答文本和结束原因等字段放进一个 JSON 响应。客户端的 `reply.choices[0].message.content` 读取完整文本。

### 5.3 流式响应

设置 `stream: true` 时，服务器在同一个 HTTP 响应里连续发回 Server-Sent Events（SSE）。客户端读取形如 `choices[0].delta.content` 的增量字段。比如先显示「梯度下降」，再接上「沿梯度的反方向更新参数。」检测到停止条件后，服务端发送结束信息并结束流。 [vLLM 的流式服务示例](https://docs.vllm.ai/en/stable/examples/deployment/async_llm_streaming/)

## 六、模型推理性能指标

### 6.1 TTFT

TTFT（Time To First Token）衡量请求到首个输出 Token 的等待时间。服务端可以读取 vLLM 的 `vllm:time_to_first_token_seconds`，其计时使用引擎为请求记录的到达时刻和首个输出 Token 时刻。 [vLLM 的请求指标](https://docs.vllm.ai/en/v0.17.1/design/metrics/)

本文的 HTTP 客户端可以直接记录**首段文本延迟**，从发出请求前计时，到程序收到首段非空 `delta.content` 为止。这个时间可以包含网络传输、排队、分词、Prefill、采样和增量解码。沿用第 3.1 节的 `client` 与 `messages`，接收流式结果时可以顺手记录每次收到文本的时刻。

```python
from time import perf_counter

t_request = perf_counter()
text_event_times = []
for chunk in client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct", messages=messages, stream=True
):
    text = "".join(choice.delta.content or "" for choice in chunk.choices)
    if text:
        text_event_times.append(perf_counter())
        print(text, end="", flush=True)

if text_event_times:
    first_text_latency = text_event_times[0] - t_request
    print(f"\n首段文本延迟 {first_text_latency:.3f} 秒")
```

### 6.2 TPOT

TPOT（Time Per Output Token）描述首个 Token 之后的平均生成间隔。令 $$m$$ 为这次回答的输出 Token 数。用同一侧记录的首个与最后一个输出 Token 时刻计时，当 $$m>1$$ 时可写为 $$(t_{\mathrm{last}}-t_{\mathrm{first}})/(m-1)$$。一次 SSE 文本事件可以携带多个 Token 的内容。客户端记录的相邻文本事件间隔应单列，它还受到增量解码和网络传输的影响。 [vLLM 的 TTFT、TPOT 和流式间隔指标](https://docs.vllm.ai/en/stable/design/metrics/#grafana-dashboard)

```python
# 这一组时间点和数量来自同一请求的输出 Token 记录
if output_token_count > 1:
    tpot = (last_token_time - first_token_time) / (output_token_count - 1)

# 这一组来自上面的客户端流式接收过程
text_event_gaps = [
    later - earlier for earlier, later in zip(text_event_times, text_event_times[1:])
]
```

### 6.3 吞吐量

每秒完成请求数描述服务能处理多少请求。输入 Tokens/s 和输出 Tokens/s 分别描述服务每秒处理多少输入位置和产生多少输出 Token。比较吞吐量时应记录并发数和输入、输出长度，否则同样的 Requests/s 可能对应很不同的计算量。

### 6.4 影响性能的因素

| 因素 | 首先影响的工作 |
|---|---|
| CPU 与主存 | HTTP 解析、分词、批次准备和调度 |
| GPU 算力 | Prefill 中的大批量矩阵计算和其他数值运算 |
| 显存容量 | 能保存的权重、KV Cache 和工作区 |
| 显存带宽 | Decode 时的权重和历史缓存读取 |
| Prompt 长度与输出长度 | Prefill 要处理的位置数和 Decode 要迭代的次数 |
| 并发数与 Scheduler | 排队时间、可并行的工作量和缓存空间分配 |
| 网络与多 GPU 通信 | 请求和回复传输，以及卡间数据交换 |

## 七、Agent 调用模型时的数据流程

### 7.1 Agent Runtime

把任务扩展成「解释梯度下降算法，并用 Python 验算一步」。Agent Runtime 维护任务状态、组织消息、读取所需的 Memory 和 Skills、把可用工具说明交给模型，并在每轮处理模型返回的内容。

### 7.2 Tool Calling

假设模型选取 $$f(x)=x^2$$、初值 $$x=2$$、学习率 $$0.1$$。Agent Runtime 从工具调用中取出 Python 参数，得到下面要执行的代码。

```python
print(2 - 0.1 * (2 * 2))
```

工具返回 `1.6`。Agent Runtime 把返回值与对应的 Tool Call 一同加入上下文，再请求模型说明从 `2` 更新到 `1.6` 的原因。

在第二次请求之前，消息里要保留模型返回的工具调用。工具消息通过 `tool_call_id` 指回那次调用。

```python
agent_messages = [{"role": "user", "content": "解释梯度下降算法，并用 Python 验算一步"}]
assistant = call_model(agent_messages, tools=[python_tool])
call = assistant.tool_calls[0]
value = run_python(call.arguments)  # 本例输出 1.6

agent_messages.append(assistant)
agent_messages.append({"role": "tool", "tool_call_id": call.id, "content": str(value)})
explanation = call_model(agent_messages)
```

### 7.3 Agent Runtime 与模型服务

Agent 和模型服务可以作为两个进程运行，用 HTTP API 连接。每次调用都会进入服务的分词、调度和生成流程。当前缀 Token 匹配，且前缀缓存块满足复用条件时，推理引擎可以读取已有的 K 和 V，只为需要新计算的位置做 Prefill。Agent 的总耗时还包含多次模型调用、中间工具执行和结果传输。 [vLLM 的前缀缓存设计](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [AI Agent 的系统设计、工程技巧与安全控制](/blog/ai-agent-system-design/)

## 八、整个系统中的五类核心数据

| 数据 | 取得时刻 | 使用位置 | 释放或复用时刻 |
|---|---|---|---|
| 模型权重 | 服务启动时从 SSD 加载 | GPU 显存中的模型实例 | 模型实例卸载时释放显存副本，SSD 文件保留 |
| 输入数据 | 客户端编码请求，服务端分词，CPU 逐轮组装批次 | 主存请求状态、主机和 GPU 的输入缓冲区 | 复制完成后可复用主机批次缓冲区，依赖的 Kernel 执行完后可复用 GPU 输入缓冲区，请求状态保存到请求结束 |
| 中间激活值 | 每轮前向计算中产生 | GPU 寄存器、片上内存和工作区 | 依赖它的运算执行完后，对应存储可供下一轮使用 |
| KV Cache | 服务启动时预留块池，调度时为请求分配块 | GPU 显存中的各层 Key 和 Value | 请求结束时释放引用，空闲块回到块池，符合条件的前缀块可供后续请求使用 |
| 输出数据 | GPU 计算 Logits 并采样，服务端增量解码 | GPU 输出缓冲区、服务端主存、客户端 | 复制和后续 GPU 读取完成后可复用设备缓冲区，服务端发送完成后可以回收回复数据 |

一轮计算完成和请求结束是两个时刻。前者让临时工作区可以重用，后者让请求归还缓存块引用。块池本身是引擎持续使用的显存预留区。

```python
request_cache = kv_pool.attach(request)

# 每轮前向计算使用一份工作区
scratch = workspace.borrow()
forward_done = launch_forward(batch, request_cache, workspace=scratch)
workspace.reuse_after(scratch, forward_done)

# 请求结束后归还这条请求持有的状态
kv_pool.release_references(request_cache)
release_request_state(request)
```

## 九、端到端数据链路
{: #end-to-end}

图中 `p₁ … p₃₄` 是完整的输入序列，`y₁`、`y₂`、`y₃` 是依次采样的输出。`34 + k` 中的 `k` 是已送回模型做前向计算的输出 Token 数。

沿用第 3.1 节的请求 A，先用 Prefill 得到首个输出，再把每次采样的结果送回下一轮。这里用结束 Token 和最大输出长度作为停止条件。调度器在两次前向计算之间按前文的批次规则安排 GPU 工作。

```python
input_ids = encode_chat(messages)
request_cache = kv_pool.attach(request)
output_id = prefill(input_ids, request_cache)
position = len(input_ids)  # 首轮 Decode 写入位置 34

for sent in range(max_output_tokens):
    if output_id == eos_token_id:
        break
    send_sample(output_id)
    if sent + 1 == max_output_tokens:
        break
    output_id = decode_one(output_id, position, request_cache)
    position += 1

finish_stream()
kv_pool.release_references(request_cache)
release_request_state(request)
```

<div class="inference-flow" data-inference-flow>
  <div class="inference-flow__toolbar" data-inference-controls hidden>
    <div class="inference-flow__request">
      <span>请求</span>
      <strong>解释梯度下降算法</strong>
    </div>
    <div class="inference-flow__controls">
      <button class="inference-flow__play" type="button" data-inference-play>播放</button>
      <button type="button" data-inference-next>下一步</button>
    </div>
    <div class="inference-flow__timeline">
      <progress data-inference-meter aria-label="演示进度"></progress>
      <span data-inference-progress aria-hidden="true"></span>
    </div>
  </div>
  <div class="inference-flow__diagram" data-inference-diagram="overview" role="region" aria-label="请求数据流程图">
<pre><code class="language-mermaid">---
config:
  htmlLabels: false
  flowchart:
    curve: linear
    diagramPadding: 8
    rankSpacing: 28
    padding: 6
---
flowchart LR
    Client["客户端"] requestLink@--> Host["CPU"]
    Host transferLink@--> Device["GPU"]
    Device returnLink@--> Output["流式返回"]
    class Client,Host requestStage
    class Host hostStage
    class Host,Device transferStage
    class Device computeStage
    class Device,Output streamStage
    class Output finishStage
</code></pre>
  </div>
  <div class="inference-flow__readout" data-inference-readout hidden>
    <div aria-live="polite" aria-atomic="true">
      <p class="inference-flow__title" data-inference-title></p>
      <p class="inference-flow__detail" data-inference-detail></p>
    </div>
    <div class="inference-flow__host" data-inference-host-row hidden>
      <span>CPU 指令与主存数据</span>
      <code data-inference-host></code>
    </div>
    <div class="inference-flow__cache">
      <div class="inference-flow__cache-heading">
        <strong>KV Cache</strong>
        <span data-inference-cache></span>
      </div>
      <ul class="inference-flow__cache-items" data-inference-cache-items aria-label="缓存中的 Token 位置"></ul>
    </div>
    <dl class="inference-flow__values">
      <div><dt>本轮 GPU 输入</dt><dd data-inference-input></dd></div>
      <div><dt>本轮采样</dt><dd data-inference-sample></dd></div>
      <div><dt>客户端收到的内容</dt><dd data-inference-reply></dd></div>
    </dl>
  </div>
</div>

这条链路中有三个连接点值得单独观察。CUDA Kernel 在显存和片上存储之间读写张量，Scheduler 按缓存块和 Token 预算安排每轮计算，Agent Runtime 则决定何时把新的上下文经 API 交给推理服务。沿这三处看，可以明确一次等待发生在 CPU 准备、GPU 执行还是模型调用之间。
