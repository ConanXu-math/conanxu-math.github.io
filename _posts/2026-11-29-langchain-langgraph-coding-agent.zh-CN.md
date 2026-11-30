---
title: "LangChain、LangGraph 与 Coding Agent：从 Agent Loop 到完整的执行系统"
description: "跟着空白查询修复和退款审批两个例子，查看工具消息、图状态、中断恢复，以及 Coding Agent 的修复与验收过程。"
date: 2026-11-29 00:00:00 +0800
lang: zh-CN
permalink: /blog/langchain-langgraph-coding-agent/
categories: [AI 与工具]
tags: [AI Agent, LangChain, LangGraph, Coding Agent]
math: false
mermaid: true
toc: true
---

一个 GitHub Issue 要求修复搜索函数。用户提交空字符串或只有空白字符的查询时，函数应返回空列表，普通查询要保留原有的匹配行为。Coding Agent 需要找到搜索代码、复现错误、修改函数，再根据测试结果判断是否做完。系列前篇从一个 `while` 循环出发，介绍了怎样逐步给模型提供这些能力。[从一个 while 循环开始构建 Coding Agent](https://chatgpt.com/space/page_934a34b43f108191aeda864d2f116d74)

以读取 `search.py` 为例，模型先提出读取请求，工具随后打开工作目录中的文件。LangChain 可以负责模型接入和工具消息往返，LangGraph 可以负责记录状态和决定任务进入哪个环节，Coding Agent 的执行系统则负责提供项目文件、终端、测试反馈和权限边界。Claude Code 和 Codex 都提供各自的 Coding Agent 执行系统。

Python 示例使用 LangChain 1.x 的 `create_agent` 和 LangGraph 的 `StateGraph`。其中，模型对象、订单服务和工作目录等依赖由应用提供，搜索函数的修复示例可以单独运行。

## 1. Agent Loop 的基本结构

```python
def agent_loop(messages, tools):
    while True:
        response = llm(messages, tools=tools)
        messages.append(response)

        if not response.tool_calls:
            return response.text

        for call in response.tool_calls:
            result = execute(call)
            messages.append(tool_result(call.id, result))
```

程序把上下文和工具定义交给模型，执行模型请求的工具，再把结果作为一条新消息送回模型。每轮模型调用都能读到程序提供的历史，工具结果因此可以影响下一轮的决定。

### 工具请求与返回消息

假设 Agent 已经找到搜索函数所在的文件，下一轮要读取 `search.py`。模型返回的工具请求包含工具名、参数和调用标识。下面用简化的 JSON 表示消息中与这次调用有关的部分。

```json
{
  "tool_calls": [
    {"name": "read_file", "args": {"path": "search.py"}, "id": "call_1"}
  ]
}
```

程序先保留这条模型消息，再检查 `read_file` 是否开放、目标是否位于允许读取的目录。工具读到文件后，程序将结果包装成工具消息，并在 `tool_call_id` 中填入同一个 `call_1`。[LangChain Messages](https://docs.langchain.com/oss/python/langchain/messages)

```json
{
  "role": "tool",
  "tool_call_id": "call_1",
  "content": "terms = query.split()\nfirst_term = terms[0].casefold()"
}
```

下一次调用模型时，消息中同时有用户的要求、模型提出的文件读取请求，以及工具读到的代码。模型现在可以发现，`"   ".split()` 会返回 `[]`，随后访问 `terms[0]` 会触发 `IndexError`。它还可以发起新的工具请求，例如复现错误或读取已有测试。

同一条模型消息也可以请求多个工具。读取两个互不依赖的文件时，程序可以并行执行，再用各自的调用标识关联结果。如果第二次读取的文件名需要从第一次的返回内容中提取，就要先把第一次的结果送回模型，再发起下一轮调用。

## 2. LangChain 的模型、工具与 Agent 接口

客服助手会遇到同样的循环。用户问订单能否退货，模型可以先查订单的商品类别和地区，再用这两个值查对应的退货规则。开发者负责接入订单库和规则服务，LangChain 提供模型、消息、工具和结构化输出的接口。`create_agent` 使用底层的 LangGraph 运行模型和工具之间的循环。[LangChain 概览](https://docs.langchain.com/oss/python/langchain/overview) · [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)

### 工具参数与请求上下文

`get_order` 包含两类输入。订单号来自模型发出的工具请求，客户身份来自应用已经验证的会话。把身份放入 `RequestContext` 后，订单查询就能按客户和订单号一起检索，模型可填写的参数中只有订单号。

```python
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool


@dataclass
class RequestContext:
    customer_id: str


@tool
def get_order(order_id: str, runtime: ToolRuntime[RequestContext]) -> dict:
    """读取当前客户的订单，返回商品类别、地区和签收时间。"""
    return order_store.get_for_customer(runtime.context.customer_id, order_id)


@tool
def search_policy(category: str, region: str) -> str:
    """查询指定商品类别和地区的退货规则。"""
    return policy_service.lookup_return_policy(category, region)


agent = create_agent(
    model=model,
    tools=[get_order, search_policy],
    context_schema=RequestContext,
    system_prompt="根据查询结果回答客户问题。",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "订单 ORD-123 还可以退货吗？"}]},
    context=RequestContext(customer_id=authenticated_customer_id),
)
```

`@tool` 利用函数签名和说明生成模型能看到的工具定义。`ToolRuntime` 由框架在调用工具时传入。示例里的 `order_store` 负责按客户查询数据，`policy_service` 负责提供规则，`authenticated_customer_id` 来自应用的会话处理。模型可以从订单结果中读出 `category` 和 `region`，作为下一次工具调用的参数。调用活动和最终回答都可以从 `result["messages"]` 中查看。[LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)

### Middleware 的调用时机

在模型调用前，可以按当前用户的权限筛选工具或缩短过长的历史。执行工具时，可以通过 `wrap_tool_call` 记录工具名、耗时和失败信息。需要用户确认的工具可以通过人工介入机制暂停执行。上述操作都发生在每次调用的对应位置，业务查询的访问权限由工具及其后端服务执行。[LangChain Middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)

这些接口便于在 RAG、SQL、客服和内部 API 助手中复用代码。换用模型服务时，需要检查工具调用、参数和消息格式是否符合应用的要求。简单的 Coding Agent 也可以使用 `create_agent`，由应用提供代码搜索、文件编辑和命令执行工具。

## 3. LangGraph 的状态与控制流程

继续看客服应用。退款前需要校验身份，超出额度时要等待人工审批，接口调用失败后还要记录结果。可以把这些要求写成程序控制的步骤，让流程只在满足对应条件时进入退款节点。

在 LangGraph 的 Graph API 中，State 保存执行过程中的共享数据，Node 是完成某项工作的函数，Edge 决定下一步调用哪个节点。节点可以调用模型，也可以运行普通函数。边可以指向固定节点，也可以根据当前状态选择分支。

### 消息状态与合并规则

```mermaid
flowchart TD
    Start[开始] --> Model[调用模型]
    Model --> Decision{是否有工具调用}
    Decision -->|有| Tools[执行工具]
    Tools --> Model
    Decision -->|无| Answer[返回答案]
```

下面使用 LangChain 的模型消息接口和 LangGraph 的 `ToolNode`，把最初的循环写成一个 `StateGraph`。

```python
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

model_with_tools = model.bind_tools(tools)


def call_model(state):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")

agent = graph.compile()
```

`tools_condition` 检查模型的最后一条消息，有工具调用就进入 `tools` 节点，否则结束。沿用读取 `search.py` 的例子，初始状态只有一条用户消息。第一次运行 `model` 后，节点返回一条带文件读取请求的消息。接着 `ToolNode` 添加文件内容，消息总数变成三条。下一次运行 `model` 时，`state["messages"]` 就包含这三条消息。

示例中，节点可以只返回新增消息，因为 `MessagesState` 为消息字段配置了 `add_messages`。它追加新消息，也支持按消息自身的 `id` 更新已有消息。普通状态字段默认用节点返回的新值覆盖旧值。例如，测试节点返回 `{"tests_passed": False}` 后，下一节点能读到更新后的测试结果。多个并行节点需要向同一个字段写入结果时，可以给该字段指定合并规则，例如合并两个独立查询得到的文档列表。[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [ToolNode](https://reference.langchain.com/python/langgraph.prebuilt/tool_node/ToolNode)

### 业务字段与条件分支

退款流程需要单独记录订单号、金额和身份校验结果，系统才能用明确的数值和布尔值决定下一步。下面的示例以分为单位，身份校验通过后，超过 200 元的退款需要审批，200 元及以下可以进入退款节点。

```python
from typing import Literal, TypedDict


class RefundState(TypedDict, total=False):
    order_id: str
    amount_cents: int
    identity_verified: bool
    approved: bool
    refund_status: str


def route_after_identity(state: RefundState) -> Literal["reject", "review", "refund"]:
    if not state["identity_verified"]:
        return "reject"
    if state["amount_cents"] > 20_000:
        return "review"
    return "refund"


def route_after_approval(state: RefundState) -> Literal["reject", "refund"]:
    return "refund" if state["approved"] else "reject"
```

将状态和路由函数放入 `StateGraph`，由 `add_conditional_edges` 把返回值映射到下一个节点。审批节点把待审批的数据交给 `interrupt`，并在恢复后写入审批结果。

```python
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


def approve_refund(state: RefundState):
    decision = interrupt({
        "order_id": state["order_id"],
        "amount_cents": state["amount_cents"],
    })
    if not isinstance(decision, bool):
        raise ValueError("审批结果必须是布尔值。")
    return {"approved": decision}


refund_graph = StateGraph(RefundState)
refund_graph.add_node("identity", verify_order_identity)
refund_graph.add_node("review", approve_refund)
refund_graph.add_node("refund", execute_refund)
refund_graph.add_edge(START, "identity")
refund_graph.add_conditional_edges("identity", route_after_identity, {
    "reject": END,
    "review": "review",
    "refund": "refund",
})
refund_graph.add_conditional_edges("review", route_after_approval, {
    "reject": END,
    "refund": "refund",
})
refund_graph.add_edge("refund", END)

refund_agent = refund_graph.compile(checkpointer=durable_checkpointer)
```

应用提供的 `verify_order_identity` 返回 `identity_verified`。条件边读取更新后的值，根据身份和金额选择下一步。`execute_refund` 调用退款服务，再把明确返回的业务状态写入 `refund_status`。身份校验失败和人工拒绝都会结束流程。

### 人工审批的中断与恢复

假设订单的退款金额是 350 元，且身份校验通过。流程到达 `review` 时调用 `interrupt`，把订单号和金额交给应用。应用可以从默认 `invoke` 返回结果中的 `__interrupt__` 读取待审批的内容，并通过界面展示。

```python
config = {"configurable": {"thread_id": "refund-123"}}
initial_state = {"order_id": "ORD-123", "amount_cents": 35_000}
paused = refund_agent.invoke(initial_state, config=config)

# 应用收到并核验人工批准结果后，发起另一次调用。
resumed = refund_agent.invoke(Command(resume=True), config=config)
```

第二次调用使用同一个 `thread_id`，Checkpointer 便能找到这次退款申请的状态。LangGraph 从 `approve_refund` 的开头重新执行，走到 `interrupt` 时拿到 `True`，节点写入 `{"approved": True}`。随后条件边读取该值并进入 `refund` 节点。传入 `False` 时，条件边直接结束图。应用负责核验审批人，并把决定关联到提交审批时的订单和金额。[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

节点会从开头重跑，所以申请审批前的代码应允许重复执行。数据库和文件仍由各自的服务管理，退款或创建 PR 等操作需要由相应服务处理重试，避免产生重复结果。试用时可以用 `InMemorySaver` 在单个进程内观察中断和恢复。需要在进程退出后继续时，可以用连接数据库的 Checkpointer，例如 `PostgresSaver`。[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

## 4. Coding Agent 的编程环境与执行机制

回到文章开头的搜索任务。模型需要先定位搜索函数，读取调用入口和已有测试，再决定改动范围。工具执行系统为它提供工作目录和运行权限，并把每次读取、编辑或执行的结果交回模型。

### 空白查询的复现与修复

例子里的搜索函数只使用查询的第一个词，按大小写无关的方式匹配标题。读到 `search.py` 后，可以直接用空字符串和空白字符复现问题。原函数在这两类输入上都会访问一个空列表。

```python
def search(titles, query):
    terms = query.split()
    first_term = terms[0].casefold()
    return [title for title in titles if first_term in title.casefold()]
```

第一次修改有可能只在开头加上 `if not query: return []`。这个判断会让 `""` 返回空列表。`"   "` 含有三个字符，执行时仍会进入 `split()` 和 `terms[0]`。应在分词后判断 `terms` 是否为空，让空格、制表符和换行符走同一个分支。

```python
def search(titles, query):
    terms = query.split()
    if not terms:
        return []

    first_term = terms[0].casefold()
    return [title for title in titles if first_term in title.casefold()]


titles = ["LangGraph guide", "LangChain tools"]
assert search(titles, "") == []
assert search(titles, "   ") == []
assert search(titles, " \t\n ") == []
assert search(titles, "  LANGGRAPH  ") == ["LangGraph guide"]
assert search(titles, "unmatched") == []
```

最后两个断言检查普通查询。一个检查大小写和首尾空格的原有处理方式，另一个检查找不到标题时仍返回空列表。提交代码前，Agent 还需要运行相关的项目测试，因为同一个函数可能被其他入口调用。

### 工作目录、上下文与完成检查

一次修复常会用到 `rg` 搜索代码、`read_file` 读取文件、`apply_patch` 提交改动，以及通过终端运行项目的测试命令。工具执行系统负责检查目标路径和命令权限，记录退出状态和执行结果。处理较长的测试输出时，可以给模型提供失败用例、文件位置和错误信息，并让它按需读取完整输出。

围绕模型组织这些能力的执行系统称为 Coding Agent Harness。Claude Code 和 Codex 都提供这样的系统。开发者也可以自行实现 Agent Loop，或者使用通用框架组织模型调用与工作流程。[Codex as a platform](https://developers.openai.com/blog/codex-as-a-platform) · [Agent Harness 架构](https://developers.openai.com/api/docs/guides/agents-api/architecture)

```python
def coding_agent(task, repository):
    workspace = create_isolated_workspace(repository)
    state = initialize(task, workspace)

    while state.budget.can_continue():
        response = llm(
            context=build_context(state),
            tools=allowed_coding_tools(state),
        )
        state.record_response(response)

        if response.tool_calls:
            for call in response.tool_calls:
                result = guarded_execute(call, state)
                state.record_tool_result(call.id, result)
            continue

        problems = verify_completion(state)
        if not problems:
            return state.finish(response)
        state.record_feedback(problems)

    return state.incomplete("Budget exhausted")
```

`build_context` 将当前任务、项目说明、已读代码和相关的失败信息交给模型。如果历史需要压缩，应保留用户要求、已改文件和最近一次测试结果。模型可以按需重新读取相关代码和完整测试输出。

在这个修复任务中，模型停止请求工具时会触发 `verify_completion`。检查依据包括当前改动和对这份改动运行的测试。如果测试之后又编辑了文件，应重新运行受影响的测试。检查发现问题时，把缺少的测试或具体失败信息交回模型。用户可以查看改动、取消任务，或在执行系统支持恢复时从已保存的工作状态继续。

## 5. 自动修复 GitHub Issue 的流程

一个自动修复 GitHub Issue 的服务可以按固定流程工作。服务准备隔离工作目录，调用 Coding Agent，独立运行验收测试，再根据测试结果决定是继续修复，还是等待人工审批。审批通过后，服务创建 PR。每次调用 Coding Agent 时，Agent 根据当前代码和测试反馈决定搜索、修改和调试的顺序。

```mermaid
flowchart TD
    Start[收到 Issue] --> Init[准备隔离工作目录]
    Init --> Code[调用 Coding Agent]
    Code --> Test[独立验收测试]
    Test -->|未通过且还有预算| Code
    Test -->|未通过且预算耗尽| Incomplete[返回未完成]
    Test -->|通过| Review[人工审批当前改动]
    Review -->|同意| PR[创建 PR]
    Review -->|拒绝| Stop[结束任务]
```

### 验收状态与重试条件

外层图用一次 Agent 调用表示 `coding` 节点。一次调用内部可以有多轮模型和工具交互。外层只记录 Agent 调用次数，并根据独立验收的结果决定是否再次进入 `coding`。节点和路由用到的主要状态字段如下。

```python
from typing import Literal, TypedDict


class IssueState(TypedDict, total=False):
    issue: str
    workspace_path: str
    attempts: int
    max_attempts: int
    tests_passed: bool
    test_failure: str
    approved: bool


def route_after_test(state: IssueState) -> Literal["passed", "retry", "exhausted"]:
    if state["tests_passed"]:
        return "passed"
    if state["attempts"] < state["max_attempts"]:
        return "retry"
    return "exhausted"


def route_after_review(state: IssueState) -> Literal["approved", "rejected"]:
    return "approved" if state["approved"] else "rejected"
```

图中的普通边负责执行固定的顺序，条件边根据路由函数的返回值选择节点。

```python
from langgraph.graph import END, START, StateGraph

workflow = StateGraph(IssueState)
workflow.add_node("prepare", prepare_workspace)
workflow.add_node("coding", run_coding_agent)
workflow.add_node("test", run_acceptance_tests)
workflow.add_node("review", request_review)
workflow.add_node("publish", create_pull_request)
workflow.add_node("incomplete", report_incomplete)

workflow.add_edge(START, "prepare")
workflow.add_edge("prepare", "coding")
workflow.add_edge("coding", "test")
workflow.add_conditional_edges("test", route_after_test, {
    "passed": "review",
    "retry": "coding",
    "exhausted": "incomplete",
})
workflow.add_conditional_edges("review", route_after_review, {
    "approved": "publish",
    "rejected": END,
})
workflow.add_edge("publish", END)
workflow.add_edge("incomplete", END)

service = workflow.compile(checkpointer=durable_checkpointer)
```

`prepare_workspace` 创建工作目录并返回 `workspace_path`。每完成一次 `run_coding_agent` 调用，节点就更新 `attempts`。随后 `run_acceptance_tests` 在当前改动上执行服务自己的用例。断言失败时，节点将失败用例写入 `test_failure`，使下一轮 Agent 能在同一个工作目录继续处理。若测试进程因缺少依赖等原因无法启动，执行错误由服务报告。

假设初始调用次数为 0，最多允许调用两次，并且第一次提交的改动只处理了空字符串。外层状态会按下表变化。

| 节点 | 本次结果 | 下一步 |
| --- | --- | --- |
| 第一次验收 | `attempts = 1`，空格查询触发 `IndexError`。 | 走 `retry`，把失败输入和错误信息交给 Agent。 |
| 第二次验收 | `attempts = 2`，空白字符和普通查询的用例均通过。 | 走 `passed`，发起人工审批。 |
| 人工审批 | `request_review` 调用 `interrupt`，等待审阅者查看改动和验收结果。 | 收到批准后设置 `approved = True`，进入 `publish`。 |

如果第二次验收仍失败，`route_after_test` 会返回 `exhausted`，由 `report_incomplete` 保留当前改动和最后一次失败结果。这条分支结束后，调用方可以决定继续投入多少工作。

### 独立验收与发布条件

Agent 可以自行添加和运行回归测试。服务的验收用例由服务维护，并放在 Agent 无权写入的位置。人工审批应能看到改动和对应的验收结果。如果等待期间又编辑了工作目录，服务应对当前改动重新验收，再提交审批。创建 PR 前检查的两项信息是当前改动的验收结果，以及针对这份改动的审批决定。

`run_coding_agent` 可以调用一个配置了编程工具的 LangChain Agent，也可以调用现成 Coding Agent 的 CLI 或 SDK。服务交给它 Issue、工作目录和上次失败信息，再运行验收测试来决定下一步。

## 6. Deep Agents 提供的 Agent Harness

LangChain 生态中的 `deepagents` 在 LangChain 和 LangGraph 的基础上提供文件工具、上下文压缩、Subagent 和任务规划，并支持配置长期记忆。它可以用于编程、研究和数据分析等需要多轮工具调用的任务。[Deep Agents 概览](https://docs.langchain.com/oss/python/deepagents/overview)

```python
from deepagents import create_deep_agent

agent = create_deep_agent(
    model=model,
    backend=configured_sandbox_backend,
    system_prompt="在指定工作目录完成编程任务并验证结果。",
)

agent.invoke({"messages": [{"role": "user", "content": task}]})
```

默认的 `StateBackend` 将文件保存在会话状态中，适合保存任务笔记或较长的工具输出。配置 Checkpointer 后，同一会话可以在后续调用中读回这些文件。要在项目中修改代码并运行测试，可以准备含有项目和依赖的 Sandbox Backend，由它提供文件访问和 `execute`。应用仍需配置工作目录、运行权限和验收方法。[Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)

在搜索修复中，主 Agent 可以让一个只配置了代码搜索和读取工具的 Subagent 查找搜索函数及调用入口。Subagent 在自己的模型上下文里处理这些工具往返，并把相关文件和调用关系交还给主 Agent。主 Agent 再根据这份结果修改代码和运行测试。[Deep Agents Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)

## 7. 三者的优势与适用范围

| 维度 | LangChain | LangGraph | Coding Agent |
| --- | --- | --- | --- |
| 主要职责 | 组合模型、工具和通用 Agent | 管理状态及控制流程 | 执行编程任务 |
| 核心概念 | Model、Tool、Message、Middleware | State、Node、Edge、Checkpoint | Repository、Workspace、Coding Tools、Harness |
| 执行方式 | 运行通用工具调用循环 | 执行定义好的分支、循环与调度规则 | 根据代码和运行反馈决定下一步 |
| 状态与恢复 | 可通过底层 LangGraph 配置 | 可持久化状态，并在中断后恢复 | 由具体产品或 Harness 管理 |
| 文件、终端与测试 | 由应用提供工具和环境 | 由节点或工具调用 | 通常是内置的主要能力 |
| 开发者负责的工作 | 接入业务数据和工具 | 定义状态、节点、路由和外部操作规则 | 自建时需维护编程工具与执行环境 |
| 适用场景 | RAG、SQL、客服和内部 API 助手 | 审批、多步骤业务、多 Agent 调度 | 错误修复、功能开发、重构和调试 |

定位一次修复失败时，可以用 LangSmith 的 Trace 看模型请求了哪个工具、传入什么参数、工具耗时多久以及返回了什么。进入审批后，流程能否继续取决于 Checkpointer 能否用原来的 `thread_id` 读取已保存的状态。前者提供调查所需的调用记录，后者提供图继续执行所需的数据。[LangSmith Observability](https://docs.langchain.com/langsmith/observability) · [LangGraph 持久化](https://docs.langchain.com/oss/python/langgraph/persistence)

## 8. 自建 Agent Loop 的适用场景

如果目标是理解 Agent 的原理，自己写一个循环便于观察模型消息、工具协议和状态更新。开发面向工具或数据的助手时，LangChain 可以负责模型接入和通用工具循环。需要审批、强制校验或恢复长任务时，可以把这些步骤交给 LangGraph。希望 Agent 直接修改项目时，可以通过现成 Coding Agent 的 CLI 或 SDK 调用编程环境，再接入业务流程。

自建 Coding Agent Harness 时，选择取决于应用需要控制哪些行为。如果应用需要直接管理模型的原生消息协议、工具并发、上下文压缩、流式输出、执行中断或专用权限规则，可以维护自己的循环。验证工作仍要围绕具体任务进行，检查工具是否能执行所需操作、错误是否能反馈给模型，以及验收能否覆盖用户的要求。
