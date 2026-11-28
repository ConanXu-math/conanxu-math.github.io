---
title: "AI Agent 的系统设计、工程技巧与安全控制"
description: "从业务闭环、规则判定和异常恢复讲到可靠执行、权限控制与安全验证，附 Python 风格伪代码和流程图。"
date: 2026-11-28 00:00:00 +0800
lang: zh-CN
permalink: /blog/ai-agent-system-design/
categories: [AI 与工具]
tags: [AI Agent, 系统设计, Agent 安全]
math: false
mermaid: true
toc: true
---

## 前言

随着 Function Calling、RAG、Memory、Planning 等技术的发展，构建一个能够调用工具、查询数据和完成简单任务的 AI Agent 已经相对容易。

当 Agent 进入企业业务流程，开始处理退款、审批、资源调度、故障排查和数据管理等任务时，还需要解决一系列工程问题：

- 如何保证业务规则得到准确执行？
- 如何处理信息不足、证据冲突和环境变化？
- 如何协调多层控制、多维判定与动态决策？
- 如何防止大模型产生错误决策并执行违规操作？
- 如何保护 API Key、Access Token 和敏感业务数据？
- 如何防止 Prompt Injection、权限提升和工具滥用？
- 如何在任务中断后安全恢复，并验证最终结果？

这些问题涉及 Agent 的决策架构、控制机制、状态管理、信息安全和执行可靠性。

本文系统归纳业务型 Agent 的通用工程技巧，每种主要机制均提供代码或伪代码，帮助开发者理解其设计与应用方式。

---

## Part I：Agent 的基础架构

### 业务闭环（Closed-loop Execution）

业务型 Agent 应具备完整的任务执行闭环：

```mermaid
flowchart TD
    A[业务事件] --> B[理解任务]
    B --> C[获取数据与证据]
    C --> D[规则判定]
    D --> E[生成执行方案]
    E --> F[安全与权限校验]
    F --> G[执行业务操作]
    G --> H[验证业务结果]
    H --> I{目标是否完成}
    I -->|是| J[结束任务]
    I -->|否| K[异常处理与重新决策]
    K --> C
```

一个通用的任务执行过程可以表示为：

```python
def run_agent(event, principal):
    task = create_task(event, principal)

    for _ in range(task.max_steps):
        context = collect_context(task)
        proposal = generate_proposal(task, context)
        decision = evaluate_proposal(proposal, context)

        if decision.requires_information:
            return suspend_for_information(task, decision)

        if decision.requires_approval:
            return suspend_for_approval(task, decision)

        if decision.allowed is False:
            task = handle_business_event(task, decision)
            continue

        result = execute_authorized_action(task, proposal)
        verification = verify_result(task, result)

        if verification.completed:
            return complete_task(task, result)

        task = handle_verification_failure(task, verification)

    return escalate_to_human(task, reason="STEP_LIMIT")
```

任务完成需要由业务状态确认。例如，退款记录已经成功写入、排班表已经完成更新、维修工单已经创建。

模型回复“任务已完成”无法单独证明业务操作成功。

### 状态分离（State Separation）

Agent 通常需要管理多种不同性质的状态。

| 状态类型 | 管理内容 |
|---|---|
| Business State | 订单、库存、排班、工单等业务数据 |
| Task State | 当前任务进度、待处理事项 |
| Decision State | 规则判定、证据和候选方案 |
| Execution State | 工具调用及操作结果 |
| Security State | 用户身份、权限、审批与风险 |
| Conversation State | 用户对话和交互历史 |

代码示例：

```python
@dataclass
class AgentTask:
    task_id: str
    tenant_id: str
    principal_id: str
    goal: str

    status: TaskStatus
    business_version: int

    evidence: list
    decisions: list
    attempted_candidates: list
    execution_records: list

    pending_approval_id: str | None
    security_context_id: str

    max_steps: int
    version: int
```

会话历史负责提供语义背景，关键业务状态由程序独立维护。

`security_context_id` 只保存安全上下文的引用，访问凭证应由独立安全组件管理。

### 多层控制（Hierarchical Control）

将 Agent 的处理过程划分为多个具有独立职责的逻辑控制层。

| 控制层 | 职责 |
|---|---|
| Identity Control | 身份验证 |
| Intent Control | 意图识别与业务范围判定 |
| Information Control | 信息完整性及证据核验 |
| Task Control | 任务生命周期管理 |
| Decision Control | 候选方案生成 |
| Rule Control | 业务规则与约束判定 |
| Risk Control | 风险识别与分级 |
| Authorization Control | 操作权限校验 |
| Execution Control | 参数、状态与执行条件校验 |
| Result Control | 业务结果验证 |

一种控制管道的设计方式：

```python
def process_request(request):
    principal = authentication.verify(request)

    intent = intent_controller.evaluate(
        request.content
    )

    scope_controller.require_allowed(
        principal, intent
    )

    context = information_controller.collect(
        principal, intent
    )

    task = task_controller.create(
        principal, intent, context
    )

    proposal = decision_controller.generate(task)

    rule_controller.require_valid(task, proposal)
    risk_controller.require_acceptable(task, proposal)
    authorization_controller.require_allowed(task, proposal)

    result = execution_controller.execute(task, proposal)

    return result_controller.verify(task, result)
```

每一层都应具有明确的输入、输出、中断条件和操作权限。

这些控制层可以由普通函数、模块或工作流节点组成，无须分别建立独立服务。

### 大模型与确定性程序协同

大模型适合自然语言理解、信息提取、方案生成和交互。确定性程序适合保障精确计算、规则校验、权限控制和业务数据修改。

以退款为例：

```python
intent = llm.generate_structured(
    user_message,
    schema=RefundIntent
)

order = order_service.get_authorized_order(
    principal=principal,
    order_id=intent.order_id
)

refund_amount = refund_calculator.calculate(
    order=order,
    items=intent.items,
    policy=refund_policy
)

decision = refund_policy.evaluate(
    order=order,
    amount=refund_amount,
    reason=intent.reason
)
```

大模型负责识别退款原因和申请商品，退款金额由确定性函数计算。

涉及金额时，可以使用整数分或 `Decimal`，并明确货币单位、精度和舍入规则。

```python
from decimal import Decimal, ROUND_HALF_UP

def allocate_discount(price, total, discount):
    require(total > 0, InvalidOrderTotal)

    amount = price / total * discount

    return amount.quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP
    )
```

这只是优惠分摊示例。完整退款计算还需要处理优惠门槛、累计退款、舍入余量和具体店铺政策。

---

## Part II：规则判定与决策控制

### 级联判定（Cascaded Decision）

具有前后依赖关系的规则可以按照顺序判定。

```python
def evaluate_refund(task):
    order = get_authorized_order(task)

    if order is None:
        return Decision("ORDER_UNAVAILABLE")

    if order.status != "DELIVERED":
        return Decision("ORDER_STATUS_INVALID")

    policy = select_applicable_policy(task, order)

    if policy.status == "UNKNOWN":
        return Decision("NEED_INFORMATION")

    eligibility = policy.evaluate_eligibility(order, task)

    if eligibility.status != "PASS":
        return eligibility

    return evaluate_refund_risk(task, order)
```

例如，只有确认订单存在并且用户拥有访问权限后，才进入售后规则判定。

级联判定适合处理存在明确依赖关系的业务条件，也能够减少不必要的工具调用。

### 并行判定（Parallel Evaluation）

相互独立的规则可以并行检查。

```python
async def evaluate_candidate(employee, shift, snapshot):
    checks = await asyncio.gather(
        check_skill(employee, shift),
        check_availability(employee, shift),
        check_weekly_hours(employee, shift, snapshot),
        check_schedule_conflict(employee, shift, snapshot)
    )

    return DecisionReport(
        results=checks,
        allowed=all(
            result.status == "PASS"
            for result in checks
        )
    )
```

并行检查应尽量使用同一业务数据版本，避免多个判定分别读取到不同时间的业务状态。

每项规则保留独立结果，有利于定位候选方案被拒绝的具体原因。

### 交叉校验（Cross-check）

同一项关键事实可以通过不同来源进行核验。

```python
def verify_warranty(device_id):
    internal = asset_service.get_warranty(device_id)
    external = supplier_service.get_warranty(device_id)

    if internal is None or external is None:
        return Decision("UNKNOWN")

    if internal.expiry_date != external.expiry_date:
        return Decision(
            status="CONFLICT",
            evidence=[internal.reference, external.reference]
        )

    return Decision(
        status="PASS",
        value=internal.expiry_date
    )
```

例如设备保修记录可以来自设备台账、采购记录和供应商系统。

如果多个来源使用同一份原始数据，它们的独立验证价值有限。交叉校验应关注证据来源的独立性、可信程度和更新时间。

### 多值判定（Multi-valued Decision）

Agent 经常面临信息不足、证据冲突和数据过期，因此可以扩展传统布尔判定。

```python
from enum import Enum

class Verdict(Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    CONFLICT = "CONFLICT"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    STALE = "STALE"
```

| 状态 | 含义 | 处理方式 |
|---|---|---|
| PASS | 条件满足 | 继续处理 |
| FAIL | 条件不满足 | 拦截或切换路径 |
| UNKNOWN | 信息不足 | 补充信息 |
| CONFLICT | 证据矛盾 | 重新核验 |
| NOT_APPLICABLE | 规则不适用 | 跳过规则 |
| STALE | 判定依据已经失效 | 重新查询 |

以员工工时判定为例：

```python
def check_weekly_hours(employee, shift, policy):
    if employee.weekly_hours is None:
        return Verdict.UNKNOWN

    if employee.hours_record.is_stale():
        return Verdict.STALE

    total = employee.weekly_hours + shift.hours

    if total > policy.max_weekly_hours:
        return Verdict.FAIL

    return Verdict.PASS
```

对于强制规则，只有通过判定，或者已经确认规则不适用，才允许继续执行相关业务操作。

### 规则适用性（Rule Applicability）

业务规则需要具有明确的适用范围。

例如超过七天无理由退货期限的订单，仍然可能适用质量问题处理政策。

```python
def select_refund_policy(intent):
    if intent.reason is None:
        return Decision("UNKNOWN")

    match intent.reason:
        case "CHANGE_OF_MIND":
            return seven_day_return_policy

        case "QUALITY_ISSUE":
            return warranty_policy

        case "SHIPPING_DAMAGE":
            return shipping_claim_policy

        case _:
            return Decision("MANUAL_REVIEW")
```

规则适用性需要单独判定。

```python
def evaluate_rule(rule, context):
    scope = rule.check_scope(context)

    if scope == Verdict.UNKNOWN:
        return Verdict.UNKNOWN

    if scope == Verdict.FAIL:
        return Verdict.NOT_APPLICABLE

    return rule.check_condition(context)
```

这样可以防止 Agent 将某一类业务政策错误应用于其他业务场景。

### 规则外置（Externalized Rules）

业务规则应能够独立管理、版本化和测试。

例如使用 YAML：

```yaml
rules:
  - id: SHIFT-001
    version: 3
    scope: employee_assignment
    type: mandatory

    required_evidence:
      - weekly_hours
      - additional_hours

    condition:
      operator: lte
      expression: total_weekly_hours
      value: 40

    on_fail: exclude_candidate
    on_unknown: collect_information
```

通过规则引擎执行：

```python
def evaluate_rules(context, rule_version):
    rules = rule_repository.load(rule_version)

    return [
        rule_engine.evaluate(rule, context)
        for rule in rules
    ]
```

业务规则可以通过 JSON、YAML、数据库或代码函数管理。

规则表达式应使用受限制的规则语言或成熟规则引擎处理，禁止直接使用 `eval()` 执行外部配置。

### 规则优先级与独立仲裁（Rule Priority & Arbitration）

规则可以按照性质分类。

| 类别 | 示例 |
|---|---|
| Security | 身份与权限控制 |
| Compliance | 工时和法规限制 |
| Eligibility | 业务资格条件 |
| Risk | 资金或交易风险 |
| Optimization | 成本与效率目标 |
| Preference | 用户个人需求 |

例如退款资格满足，但交易风险较高。

```python
def arbitrate_refund(eligibility, risk, authorization):
    if authorization.status != "PASS":
        return "DENY_EXECUTION"

    if eligibility.status == "FAIL":
        return "CHECK_OTHER_POLICIES"

    if eligibility.status != "PASS":
        return "COLLECT_EVIDENCE"

    if risk.level == "HIGH":
        return "MANUAL_REVIEW"

    if risk.level == "UNKNOWN":
        return "COLLECT_RISK_INFORMATION"

    return "READY_FOR_EXECUTION_CHECK"
```

资格、风险和授权应分别保存。

用户可能具备退款资格，但当前风险状态要求人工审核。

独立仲裁负责处理这些不同维度的判定结果。

### 一票否决（Veto Mechanism）

强制规则具有独立拦截能力。

```python
def enforce_mandatory_rules(results):
    for result in results:
        if not result.blocking:
            continue

        if result.status not in {
            "PASS",
            "NOT_APPLICABLE"
        }:
            return Decision(
                allowed=False,
                blocking_rule=result.rule_id,
                reason=result.status
            )

    return Decision(allowed=True)
```

例如员工时薪较低、具备岗位技能、愿意顶班，但周工时超出上限，该员工仍然需要被排除。

所有适用的强制规则均需满足，优化评分无法抵消强制规则的失败结果。

### 决策表（Decision Table）

通过决策表管理多个条件与业务动作之间的关系。

| 退款资格 | 风险状态 | 凭证状态 | 处理动作 |
|---|---|---|---|
| PASS | LOW | COMPLETE | 执行前校验 |
| PASS | LOW | MISSING | 补充凭证 |
| PASS | HIGH | 任意 | 人工审核 |
| PASS | UNKNOWN | 任意 | 补充风险信息 |
| FAIL | 任意 | 任意 | 检查其他适用规则 |

代码可以采用明确的条件映射：

```python
decision_table = {
    ("PASS", "LOW", "COMPLETE"): "VALIDATE_EXECUTION",
    ("PASS", "LOW", "MISSING"): "REQUEST_EVIDENCE",
    ("PASS", "HIGH", "*"): "MANUAL_REVIEW",
    ("PASS", "UNKNOWN", "*"): "COLLECT_RISK_DATA",
    ("FAIL", "*", "*"): "CHECK_OTHER_POLICIES"
}

def decide(eligibility, risk, evidence):
    return decision_engine.match(
        table=decision_table,
        values=(eligibility, risk, evidence),
        conflict_policy="ERROR",
        default="UNRESOLVED_DECISION"
    )
```

`decision_engine.match()` 代表能够处理通配条件、匹配冲突与规则顺序的决策表组件。

决策表需要覆盖合法的条件组合，并明确未覆盖条件的处理方式。安全条件尚未明确时应禁止相关操作。

### 约束求解（Constraint Solving）

资源分配类任务通常包含多个强制约束和优化目标。

```python
def find_candidates(employees, shift, policy):
    feasible = [
        employee
        for employee in employees
        if check_skill(employee, shift) == Verdict.PASS
        and check_availability(employee, shift) == Verdict.PASS
        and check_weekly_hours(
            employee, shift, policy
        ) == Verdict.PASS
    ]

    return sorted(
        feasible,
        key=lambda employee:
            calculate_shift_cost(employee, shift)
    )
```

对于多人组合排班，可以使用 OR-Tools CP-SAT 等成熟约束求解器。

```python
model = CpModel()

assignment = {
    employee.id: model.new_bool_var(employee.id)
    for employee in employees
}

for employee in employees:
    model.add(
        employee.weekly_hours
        + assignment[employee.id] * shift.hours
        <= policy.max_weekly_hours
    )

model.add(
    sum(
        assignment[e.id]
        for e in employees
        if e.certified
    ) >= required_certified_staff
)

model.minimize(
    sum(
        assignment[e.id] * calculate_cost_in_cents(e, shift)
        for e in employees
    )
)

status = solver.solve(model)
```

完整排班模型还需要加入时间冲突、兼职人数、员工可用性和岗位覆盖等约束。

求解器负责搜索可行方案，Agent 负责理解任务、组织参数和处理求解结果。

---

## Part III：证据、上下文与模型决策

### 证据驱动决策（Evidence-driven Decision）

每项关键判定都应能够关联具体证据。

```python
@dataclass
class Evidence:
    evidence_id: str
    source: str
    field: str
    value: object
    observed_at: datetime
    version: int
    verification_status: str
```

例如判断员工是否可以顶班：

```python
def evaluate_employee(employee, evidence):
    required_fields = [
        "skill_certificate",
        "weekly_hours",
        "availability",
        "employee_confirmation"
    ]

    missing = evidence_store.find_missing(
        evidence,
        required_fields
    )

    if missing:
        return Decision(
            status="UNKNOWN",
            missing_fields=missing
        )

    return evaluate_assignment_rules(employee, evidence)
```

证据充分性判定能够限制 Agent 在信息不足时采取的操作。

### 槽位填充与主动追问（Slot Filling）

将任务所需的信息表示为结构化字段。

```python
class RepairRequest(BaseModel):
    room_id: str | None = None
    device_type: str | None = None
    symptoms: str | None = None
    operating_mode: str | None = None
    damage_cause: str | None = None
```

根据当前任务状态确定需要补充的信息：

```python
def next_question(task):
    required_fields = repair_policy.required_fields(
        task.current_stage
    )

    missing = [
        field
        for field in required_fields
        if getattr(task.request, field) is None
    ]

    if not missing:
        return None

    return llm.generate_question(
        missing_fields=missing,
        known_information=task.request
    )
```

收到用户回复后：

```python
patch = llm.generate_structured(
    user_reply,
    schema=RepairEvidencePatch
)

task.request = validate_and_merge(
    existing=task.request,
    patch=patch
)

save_task(task)
```

用户提供的新信息不能直接覆盖已经核验的权威业务数据。出现冲突时，需要保存冲突状态并进一步核验。

### 结构化输出（Structured Output）

通过明确的数据结构限制模型的输出范围。

```python
from typing import Literal
from pydantic import BaseModel, Field

class AgentProposal(BaseModel):
    action: Literal[
        "query_order",
        "request_evidence",
        "calculate_refund",
        "request_approval"
    ]

    order_id: str
    reason: str
    evidence_ids: list[str]
    confidence: float = Field(ge=0, le=1)
```

```python
proposal = llm.generate_structured(
    messages=messages,
    schema=AgentProposal
)

validated = AgentProposal.model_validate(proposal)
```

结构化输出可以保障数据格式，但仍然需要检查业务真实性、证据有效性和操作权限。

模型输出的 `confidence` 只能作为辅助信息，不能直接作为高风险操作的授权依据。

### Function Calling 与原子化工具设计

工具应具有明确的业务职责和可验证的输入输出。

```python
class QueryOrderInput(BaseModel):
    order_id: str

def query_order(args, context):
    params = QueryOrderInput.model_validate(args)

    return order_service.get_authorized_order(
        tenant_id=context.tenant_id,
        principal_id=context.principal_id,
        order_id=params.order_id
    )
```

工具注册：

```python
tool_registry.register(
    name="query_order",
    input_schema=QueryOrderInput,
    handler=query_order,
    required_permission="order:read",
    side_effect=False
)
```

常见工具包括：

```python
query_order()
query_customer_history()
evaluate_refund_rules()
calculate_refund()
request_manual_review()
execute_refund()
verify_refund_result()
```

需要特别注意，用户身份、组织编号和权限信息应来自服务端验证后的安全上下文，不能由模型自行填写。

### Context Engineering

模型上下文应根据当前任务和业务阶段动态构建。

```python
def build_context(task, principal):
    return {
        "goal": task.goal,
        "state": task.status,
        "known_facts": get_verified_facts(task),
        "relevant_rules": get_applicable_rules(task),
        "recent_events": get_relevant_events(task),
        "allowed_actions": get_allowed_actions(
            task, principal
        )
    }
```

还可以增加上下文预算控制：

```python
context = context_manager.select(
    required_facts=verified_facts,
    required_rules=applicable_rules,
    optional_history=conversation_history,
    token_budget=8000
)
```

关键业务规则和安全约束仍然保留在模型之外的程序中，避免上下文长度限制影响强制规则执行。

### RAG 与知识检索

RAG 适合处理业务手册、制度文档和非结构化知识。

```python
def retrieve_policy(query, principal):
    documents = knowledge_base.search(
        query=query,
        filters={
            "tenant_id": principal.tenant_id,
            "status": "ACTIVE"
        },
        authorization=principal.permissions,
        top_k=5
    )

    return [
        Evidence(
            source=doc.source,
            value=doc.content,
            version=doc.version,
            observed_at=doc.updated_at
        )
        for doc in documents
    ]
```

检索结果还需要进行规则版本、适用范围和访问权限校验。

RAG 返回的相关内容可以辅助理解业务政策。强制业务约束应由可执行的规则系统保障。

### 生成器、验证器与执行器分离（Generator-Verifier-Executor）

系统可以划分为四项逻辑职责：

```python
proposal = generator.generate(task, context)

verification = verifier.evaluate(
    proposal=proposal,
    evidence=context.evidence,
    rules=context.rules
)

if not verification.allowed:
    return handle_rejection(verification)

result = executor.execute(
    proposal,
    authorization=verification.authorization_reference
)

return observer.verify(task, result)
```

Generator 负责生成方案。

Verifier 负责独立验证事实、规则和约束。

Executor 负责执行已经获得授权的操作，并进行最终条件检查。

Observer 负责验证业务状态。

对于需要语义理解的复杂判断，可以引入独立模型辅助复核。

```python
review = reviewer_llm.evaluate(
    proposal=proposal,
    verified_evidence=evidence
)

if review.has_unresolved_conflict:
    return request_manual_review(review)
```

这种方式也称为 Reflection 或 Critique，但模型复核仍然可能产生相关性错误，关键规则需要独立程序校验。

### ReAct、Planning 与 Dynamic Routing

Agent 可以在有限范围内循环选择动作，根据工具反馈调整后续决策。

```python
def react_loop(task):
    for _ in range(task.max_steps):
        tools = tool_registry.allowed_for(task)

        action = llm.choose_action(
            context=build_context(task, task.principal),
            tools=tools
        )

        result = tool_gateway.invoke(
            action,
            task.security_context
        )

        task = apply_event(task, result.event)

        if task.is_terminal():
            return task

    return escalate_to_human(task, "STEP_LIMIT")
```

对于包含多个依赖任务的场景，可以使用 Plan and Execute。

```python
plan = planner.generate(
    goal=task.goal,
    available_tools=allowed_tools
)

plan_validator.require_valid(plan)

for step in plan.steps:
    dependency_validator.require_ready(step)
    result = execute_validated_step(step)
    checkpoint.save(task, step, result)
```

Semantic Routing 可以根据业务意图选择对应工作流。

```python
routes = {
    "REFUND": refund_workflow,
    "REPAIR": repair_workflow,
    "SHIFT_CHANGE": scheduling_workflow
}

intent = intent_classifier.classify(message)

require(intent in routes, UnsupportedIntent)

return routes[intent].start(message, principal)
```

所有动态路由均应受到当前任务范围、权限和状态转换规则的限制。

### 多模态证据与 Multi-Agent

多模态模型可以帮助提取照片、票据和设备图像中的信息。

```python
observation = vision_model.extract_structured(
    image,
    schema=DamageObservation
)

evidence_store.save(
    source="USER_UPLOADED_IMAGE",
    value=observation,
    verification_status="UNVERIFIED"
)
```

模型识别出的商品损伤、设备故障或票据内容应作为待核验的证据。

Multi-Agent 可以将信息提取、方案生成和规则验证分配给不同组件。

```python
facts = extraction_agent.run(task)

proposal = planning_agent.run(
    facts=facts,
    goal=task.goal
)

review = review_agent.run(
    proposal=proposal,
    evidence=facts
)

result = deterministic_verifier.evaluate(
    proposal,
    review
)
```

多个 Agent 之间应共享结构化数据、明确权限边界和统一业务状态。

---

## Part IV：异常处理与任务恢复

### 异常事件化（Event-driven Exception Handling）

将业务异常定义为具有明确含义的事件。

```python
class BusinessEvent(Enum):
    MISSING_INFORMATION = "MISSING_INFORMATION"
    EVIDENCE_CONFLICT = "EVIDENCE_CONFLICT"
    RULE_VIOLATION = "RULE_VIOLATION"
    HIGH_RISK = "HIGH_RISK"
    USER_REJECTED = "USER_REJECTED"
    RESOURCE_UNAVAILABLE = "RESOURCE_UNAVAILABLE"
    STATE_CONFLICT = "STATE_CONFLICT"
    NO_FEASIBLE_SOLUTION = "NO_FEASIBLE_SOLUTION"
    EXECUTION_UNCERTAIN = "EXECUTION_UNCERTAIN"
```

每种异常对应明确的处理机制。

```python
handlers = {
    BusinessEvent.MISSING_INFORMATION: request_information,
    BusinessEvent.EVIDENCE_CONFLICT: reconcile_evidence,
    BusinessEvent.RULE_VIOLATION: reject_or_replan,
    BusinessEvent.HIGH_RISK: request_approval,
    BusinessEvent.USER_REJECTED: replan,
    BusinessEvent.RESOURCE_UNAVAILABLE: find_alternative,
    BusinessEvent.STATE_CONFLICT: refresh_and_revalidate,
    BusinessEvent.NO_FEASIBLE_SOLUTION: escalate_to_human,
    BusinessEvent.EXECUTION_UNCERTAIN: reconcile_execution
}

def handle_event(task, event):
    require(event.type in handlers, UnsupportedEvent)

    return handlers[event.type](task, event)
```

正常业务异常通过状态与事件进行管理。无法恢复的技术错误应及时抛出，并阻止依赖相关组件的后续操作。

### 动态重新规划（Replanning）

以员工拒绝顶班为例：

```python
def handle_candidate_rejection(task, employee_id):
    task.attempted_candidates.append(employee_id)

    snapshot = schedule_service.get_current_snapshot()

    candidates = find_candidates(
        employees=snapshot.employees,
        shift=task.missing_shift,
        policy=task.policy
    )

    available = [
        candidate
        for candidate in candidates
        if candidate.id not in task.attempted_candidates
    ]

    if not available:
        return emit_event(
            task,
            "NO_FEASIBLE_SOLUTION"
        )

    return request_confirmation(
        task,
        available[0]
    )
```

重新规划时需要保留：

- 已经尝试的方案。
- 已经失败的原因。
- 最新业务状态。
- 剩余候选资源。
- 最大尝试次数和处理时限。

这样可以避免 Agent 重复联系同一个候补人员，或者在没有可行方案时持续循环。

### 渐进式降级（Graceful Degradation）

当原定目标无法完成时，可以按照经过批准的业务策略寻找替代方案。

```python
def find_alternative_plan(task):
    strategies = [
        find_single_replacement,
        find_multiple_replacements,
        request_cross_store_support,
        propose_reduced_service
    ]

    for strategy in strategies:
        proposal = strategy(task)

        if proposal is None:
            continue

        if not mandatory_rules_pass(proposal):
            continue

        if proposal.requires_approval:
            return request_approval(task, proposal)

        return proposal

    return escalate_to_human(
        task,
        "NO_FEASIBLE_SOLUTION"
    )
```

降级方案仍然需要满足适用的强制规则。

涉及业务目标、服务范围和操作权限变化时，应获得相应授权。

### 显式状态机（State Machine）

通过状态机管理 Agent 的任务生命周期。

```python
TRANSITIONS = {
    "CREATED": {"COLLECTING"},
    "COLLECTING": {"EVALUATING", "CANCELLED"},
    "EVALUATING": {
        "COLLECTING",
        "PLANNING",
        "WAITING_APPROVAL"
    },
    "PLANNING": {
        "WAITING_CONFIRMATION",
        "WAITING_APPROVAL",
        "READY_TO_EXECUTE"
    },
    "WAITING_CONFIRMATION": {
        "PLANNING",
        "EVALUATING"
    },
    "WAITING_APPROVAL": {
        "EVALUATING",
        "CANCELLED"
    },
    "READY_TO_EXECUTE": {"EXECUTING"},
    "EXECUTING": {"VERIFYING", "RECONCILING", "FAILED"},
    "RECONCILING": {"VERIFYING", "FAILED"},
    "VERIFYING": {"COMPLETED", "FAILED"}
}
```

```python
def transition(task, next_state):
    allowed = TRANSITIONS.get(task.status, set())

    require(
        next_state in allowed,
        InvalidStateTransition
    )

    task.status = next_state
    task_repository.save_with_version(task)
```

状态机控制合法的任务转换。模型不能通过生成一段文本直接修改任务状态。

### 检查点与恢复（Checkpoint & Resume）

对于需要等待外部确认或人工审批的任务，应保存检查点。

```python
def suspend_task(task):
    checkpoint.save(
        task_id=task.id,
        status=task.status,
        evidence_refs=task.evidence_refs,
        completed_operations=task.completed_operations,
        policy_version=task.policy_version,
        business_version=task.business_version,
        pending_action=task.pending_action
    )
```

恢复时：

```python
def resume_task(task_id, principal):
    task = checkpoint.load_authorized(
        task_id,
        principal
    )

    authorization.require_current(task, principal)

    reconcile_previous_operations(task)

    context = reload_business_context(task)

    return reevaluate_task(task, context)
```

检查点需要受到访问控制和数据加密保护，避免保存明文访问凭证。

### 判定失效与重新校验（Decision Invalidation）

业务状态变化后，原有判定可能失效。

```python
def is_decision_valid(decision, current_context):
    if decision.policy_version != current_context.policy_version:
        return False

    if decision.business_version != current_context.business_version:
        return False

    if utc_now() >= decision.expires_at:
        return False

    return True
```

```python
if not is_decision_valid(previous_decision, context):
    previous_decision = evaluate_again(task, context)
```

还可以记录判定所依赖的资源版本。

```python
decision.dependencies = {
    "employee:E001": 12,
    "schedule:S001": 8,
    "policy:SHIFT": 3
}
```

仅重新校验受到变化影响的业务判定，可以减少无效工具调用。

### 有限重试（Bounded Retry）

重试必须区分业务异常、暂时性技术错误和结果不明确的业务操作。

```python
def handle_tool_result(task, result):
    if result.status == "SUCCESS":
        return verify_result(task, result)

    if result.status == "BUSINESS_REJECTED":
        return handle_business_event(task, result.event)

    if result.status == "EXECUTION_UNCERTAIN":
        return reconcile_execution(task, result.operation_id)

    if result.status == "TEMPORARY_FAILURE":
        require(result.retry_safe, UnsafeRetry)

        require(
            task.retry_count < task.max_retries,
            RetryLimitExceeded
        )

        return schedule_retry_with_backoff(task, result)

    raise ToolExecutionError(result.code)
```

查询类工具可以根据错误类型设置有限重试。

涉及退款、通知发送和数据修改等操作时，应先确认执行状态，并使用幂等机制。

### 熔断机制（Circuit Breaker）

当外部工具持续失败时，可以暂停自动调用。

```python
def invoke_external_service(request):
    require(
        circuit_breaker.allow_request(),
        ServiceCircuitOpen
    )

    return monitored_client.execute(request)
```

熔断状态通常包括：

```python
class CircuitState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"
```

通过成熟熔断组件记录失败率、超时比例和恢复情况。

熔断期间，相关任务应进入明确的等待状态或人工处理流程。

### 补偿机制（Compensation）

跨系统业务操作可能出现部分成功。

例如维修工单已经创建，但维修人员预约失败。

```python
def compensate_booking_failure(task):
    require(
        task.work_order_id is not None,
        MissingWorkOrder
    )

    work_order_service.mark_pending_assignment(
        work_order_id=task.work_order_id,
        reason="BOOKING_FAILED"
    )

    audit.record(
        event="COMPENSATION_EXECUTED",
        task_id=task.id
    )
```

在包含多个外部服务的业务流程中，可以采用 Saga 模式。

```python
saga = Saga([
    Step(
        execute=create_work_order,
        compensate=cancel_pending_work_order
    ),
    Step(
        execute=reserve_technician,
        compensate=release_reservation
    )
])

saga.run(task)
```

补偿动作本身也需要具备权限校验、幂等性和业务约束检查。

对于无法撤销的外部操作，需要设计相应的业务纠正流程。

---

## Part V：可靠执行与业务一致性

### 前置条件（Precondition）

所有敏感业务操作在执行前都需要独立校验。

```python
def validate_refund_preconditions(order, command, principal):
    require(
        order.tenant_id == principal.tenant_id,
        AccessDenied
    )

    require(
        principal.has_permission("refund:execute"),
        AccessDenied
    )

    require(
        order.status == "REFUND_APPROVED",
        InvalidOrderState
    )

    require(
        command.amount > 0,
        InvalidRefundAmount
    )

    require(
        command.amount <= order.refundable_amount,
        RefundLimitExceeded
    )

    require(
        not order.risk_blocked,
        RiskBlocked
    )
```

前置条件应位于最终业务接口中，防止模型通过其他调用路径绕过校验。

### 后置条件（Postcondition）

工具返回成功后，需要查询实际业务结果。

```python
def verify_refund(order_id, refund_id, expected_amount):
    refund = payment_service.get_refund(refund_id)
    order = order_service.get(order_id)

    require(refund.status == "SUCCEEDED", RefundUnconfirmed)

    require(
        refund.amount == expected_amount,
        RefundAmountMismatch
    )

    require(
        refund.order_id == order.id,
        RefundOrderMismatch
    )

    require(
        order.total_refunded <= order.maximum_refundable,
        BusinessInvariantViolation
    )

    return VerificationResult(completed=True)
```

Agent 只能在相关后置条件得到确认后报告任务已经完成。

### 业务不变量（Invariant）

业务不变量是系统在任何合法状态下都必须满足的条件。

```python
def validate_order_invariants(order):
    require(
        order.total_refunded >= 0,
        BusinessInvariantViolation
    )

    require(
        order.total_refunded <= order.maximum_refundable,
        BusinessInvariantViolation
    )
```

可以通过数据库约束进一步保障：

```sql
ALTER TABLE orders
ADD CONSTRAINT valid_refund_total
CHECK (
    total_refunded >= 0
    AND total_refunded <= maximum_refundable
);
```

对于跨记录约束，例如排班时间冲突，需要结合事务、数据库约束或适当的并发控制机制处理。

### 幂等性（Idempotency）

同一项业务操作可能因为网络重试、重复消息或 Agent 重复调用而被多次提交。

```python
def submit_operation(command, principal):
    authorize_command(principal, command)

    operation_key = derive_operation_key(
        principal.tenant_id,
        command.business_operation_id
    )

    payload_hash = canonical_payload_hash(command)

    with database.transaction():
        existing = operation_store.get_for_update(
            operation_key
        )

        if existing is not None:
            require(
                existing.payload_hash == payload_hash,
                IdempotencyConflict
            )

            return existing.status

        operation_store.create_unique(
            key=operation_key,
            payload_hash=payload_hash,
            status="PENDING"
        )

        outbox.enqueue_unique(
            operation_key,
            command
        )

    return "PENDING"
```

幂等标识需要与明确的业务操作绑定，并对重复标识但不同参数的请求进行拦截。

对于外部支付服务，还应使用服务方提供的幂等机制，并核验交易结果。

### 并发控制与 TOCTOU

TOCTOU（Time-of-check to Time-of-use）描述条件校验与操作执行之间发生状态变化的风险。

例如 Agent 确认员工可以顶班，但另一个门店随后安排了该员工。

可以通过版本检查与事务处理。

```python
def assign_employee(command):
    with database.transaction():
        employee = employee_repository.lock(
            command.employee_id
        )

        schedule = schedule_repository.lock(
            command.schedule_id
        )

        require(
            schedule.version == command.expected_version,
            StateConflict
        )

        validate_assignment(
            employee,
            schedule,
            command
        )

        schedule_repository.assign(command)

        schedule_repository.increment_version(
            schedule.id
        )
```

对于本地业务数据修改，可以通过事务保障操作原子性。

涉及多个外部系统的操作，则需要结合状态核对、Outbox、Saga 和补偿机制。

### Dry Run 与 What-if Analysis

在执行业务操作之前，可以通过只读方式预览执行结果。

```python
def preview_assignment(employee, shift, snapshot):
    projected = schedule_projector.apply(
        snapshot=snapshot,
        employee=employee,
        shift=shift
    )

    return {
        "projected_hours": projected.weekly_hours,
        "additional_cost": projected.additional_cost,
        "violations": validate_schedule(projected),
        "business_version": snapshot.version
    }
```

What-if Analysis 可以根据不同条件生成候选结果：

```python
scenarios = [
    {"employee_id": "E001"},
    {"employee_id": "E002"},
    {"employee_id": "E003"}
]

results = [
    preview_scenario(snapshot, scenario)
    for scenario in scenarios
]
```

预览操作应保证没有业务副作用。真正执行时仍需重新校验最新状态与授权。

### 人机协同（Human-in-the-loop）

人工审批应当与明确的业务操作绑定。

```python
approval = approval_service.create(
    task_id=task.id,
    tenant_id=task.tenant_id,
    action="REFUND",
    resource_id=order.id,
    parameters_hash=canonical_payload_hash(command),
    business_version=order.version,
    expires_at=approval_expiry
)
```

恢复任务时：

```python
def verify_approval(approval, command, principal):
    require(approval.status == "APPROVED", ApprovalRequired)

    require(
        approval_service.is_authorized_approver(approval),
        InvalidApprover
    )

    require(
        approval.parameters_hash
        == canonical_payload_hash(command),
        ApprovalScopeMismatch
    )

    require(
        utc_now() < approval.expires_at,
        ApprovalExpired
    )

    require_current_business_authorization(
        principal, command
    )
```

如果退款金额、资源对象或者关键业务条件发生变化，应重新判定原审批是否仍然有效。

---

## Part VI：Agent 信息安全与权限控制

### 纵深防御（Defense in Depth）

Agent 安全需要覆盖整个系统生命周期。

```mermaid
flowchart TD
    A[用户与外部输入] --> B[身份认证]
    B --> C[输入校验与任务范围控制]
    C --> D[上下文与敏感数据过滤]
    D --> E[LLM Agent]
    E --> F[工具调用网关]
    F --> G[权限与资源归属校验]
    G --> H[业务规则与风险校验]
    H --> I[隔离执行环境]
    J[凭证管理服务] --> I
    I --> K[业务系统]
    K --> L[结果验证]
    L --> M[输出安全检查]
    M --> N[用户]
    F --> O[安全审计]
    I --> O
```

一个通用的安全策略可以表示为：

```python
def authorize_action(context, action, resource):
    require(context.authenticated, AuthenticationRequired)

    require(
        action in context.allowed_actions,
        AccessDenied
    )

    require(
        resource.tenant_id == context.tenant_id,
        AccessDenied
    )

    require(
        task_policy.allows(context.task_id, action, resource),
        TaskScopeViolation
    )

    require(
        data_policy.allows(context, action, resource),
        DataAccessDenied
    )

    return AuthorizationDecision(allowed=True)
```

即使某一层安全检测出现漏报，其他独立控制层仍然可以阻止相关违规操作。

### Token 的分类与保护方式

Agent 系统中常见的 Token 包括：

| 类型 | 用途 | 保护机制 |
|---|---|---|
| API Key | 调用服务 | 密钥管理、加密存储 |
| Access Token | 访问业务资源 | 短期有效、权限限制 |
| Refresh Token | 刷新访问凭证 | 安全存储、轮换与撤销 |
| JWT | 承载身份或授权声明 | 签名验证、必要时加密 |
| Session Token | 用户会话标识 | 安全 Cookie、会话管理 |
| LLM Token | 文本处理单位 | 上下文与原始数据保护 |

Token 安全需要综合考虑加密、签名、权限、有效期和使用环境。

JWT 可以采用 JWS 签名格式，也可以采用 JWE 加密格式。

签名格式的 Payload 通常可以直接解码读取，因此应避免存放密码、API Key、个人敏感信息等内容。

### JWT 签名与验证

JWT 的签名验证需要使用可信密钥和预先确定的算法。

以下采用 PyJWT 风格代码：

```python
import jwt

def verify_access_token(token, trusted_public_key):
    claims = jwt.decode(
        token,
        key=trusted_public_key,
        algorithms=["RS256"],
        issuer="https://identity.example.com",
        audience="agent-api",
        options={
            "require": [
                "exp",
                "iat",
                "iss",
                "aud",
                "sub"
            ]
        }
    )

    token_policy.require_access_token_type(token)

    identity_service.require_active_subject(
        claims["sub"]
    )

    revocation_service.require_active_token(claims)

    return claims
```

关键措施包括：

- 使用可信签发者提供的公钥。
- 固定允许的签名算法。
- 检查 Token 的签发者、接收方和有效期。
- 区分 Access Token 与 ID Token 等不同用途的凭证。
- 根据系统设计检查撤销状态。

密钥选择应限定于可信签发者的密钥集合，不能信任 Token 自行指定的任意密钥地址。

### Token 加密（JWE）

如果 Token 内容必须保密，可以使用成熟 JOSE 库支持的 JWE 加密能力。

```python
encrypted_token = jose_library.encrypt(
    plaintext=serialized_claims,
    recipient_public_key=recipient_public_key,
    key_management_algorithm="RSA-OAEP-256",
    content_encryption_algorithm="A256GCM"
)
```

接收方使用对应密钥解密：

```python
claims = jose_library.decrypt(
    encrypted_token,
    recipient_private_key,
    allowed_key_algorithms=["RSA-OAEP-256"],
    allowed_content_algorithms=["A256GCM"]
)
```

以上为 JOSE 库接口伪代码。

JWE 保护内容机密性与密文完整性。如果还需要确认特定签发者身份，应采用相应的签名验证机制，例如验证内部签名 JWT。

加密后的 Bearer Token 如果被窃取，仍然可能遭到滥用，因此还需要有效期、权限范围和重放防护。

### Token 哈希存储（Token Hashing）

对于系统自行签发的高随机性、不透明访问令牌，可以仅保存其校验值。

```python
import secrets
import hmac

def issue_opaque_token(principal):
    raw_token = secrets.token_urlsafe(32)

    token_digest = hmac.digest(
        token_hash_key,
        raw_token.encode(),
        "sha256"
    )

    token_repository.save(
        digest=token_digest,
        principal_id=principal.id,
        expires_at=utc_now() + timedelta(minutes=10)
    )

    return raw_token
```

验证时：

```python
def verify_opaque_token(raw_token):
    digest = hmac.digest(
        token_hash_key,
        raw_token.encode(),
        "sha256"
    )

    record = token_repository.find_by_digest(digest)

    require(record is not None, InvalidToken)
    require(not record.revoked, RevokedToken)
    require(utc_now() < record.expires_at, ExpiredToken)

    return record.principal_id
```

`token_hash_key` 需要由独立的密钥管理机制保护。

如果系统必须使用第三方 API 的原始 Token，则需要采用可恢复的安全存储，例如 Secrets Manager 或受 KMS 保护的加密存储。

### Token 生命周期、轮换与撤销

Access Token 可以采用较短的有效期限和明确的权限范围。

```python
token = identity_provider.issue_access_token(
    subject=principal.id,
    audience="refund-api",
    scope=["order:read", "refund:request"],
    expires_in=600
)
```

OAuth 客户端可以通过成熟身份认证组件使用 Authorization Code + PKCE。

```python
authorization_request = oauth_client.begin_authorization(
    pkce=True,
    requested_scopes=["order:read"]
)

tokens = oauth_client.complete_authorization(
    callback=request,
    validate_state=True,
    validate_pkce=True
)
```

如果使用 OpenID Connect，还需要按照对应流程验证 ID Token 和 nonce。

Refresh Token 轮换：

```python
tokens = oauth_provider.refresh(
    refresh_token=credential_store.get(token_reference)
)

credential_store.replace_atomically(
    old_reference=token_reference,
    new_refresh_token=tokens.refresh_token
)
```

Refresh Token 重放检测需要由授权服务器实现。

```python
if authorization_server.detect_refresh_token_reuse(token):
    authorization_server.revoke_token_family(token.family_id)
    security_audit.record("REFRESH_TOKEN_REUSE")
```

对于公共客户端，OAuth 安全最佳实践要求采用 Refresh Token 轮换或发送方约束机制。

Token 有效期和轮换频率应根据业务风险与身份服务策略设置。

### Token 重放防护（Replay Protection）

Bearer Token 的持有者通常可以在其有效范围内使用该凭证。

对于高风险接口，可以采用 DPoP 或 mTLS，将 Token 与特定发送方关联。

```python
def verify_sender_constrained_request(request):
    claims = verify_access_token(request.access_token)

    proof = dpop_verifier.verify(
        proof=request.dpop_proof,
        method=request.method,
        target_uri=request.canonical_uri,
        access_token=request.access_token,
        expected_key_binding=claims["cnf"]
    )

    replay_store.require_new(
        issuer=claims["iss"],
        proof_id=proof.jti,
        expires_at=proof.replay_window_end
    )

    return claims
```

DPoP 验证应由符合标准的成熟组件处理，包括签名、请求方法、目标 URI、时间窗口和 Token 绑定等检查。

重放防护与业务幂等性具有不同职责，敏感操作通常需要同时考虑两项机制。

### Web 会话安全（Session Security）

浏览器中的会话凭证可以通过安全 Cookie 管理。

```python
response.set_cookie(
    key="__Host-session",
    value=session_token,
    secure=True,
    httponly=True,
    samesite="lax",
    path="/",
    max_age=1800
)
```

对于会改变业务状态的请求：

```python
def handle_browser_action(request):
    principal = session_service.authenticate(request)

    csrf_service.require_valid(request)

    authorization.require_permission(
        principal,
        request.action
    )

    return execute_business_action(request, principal)
```

需要同时考虑会话有效期、退出登录、主动撤销和 CSRF 防护。

`HttpOnly` 可以限制客户端脚本直接读取 Cookie，但仍需要防止 XSS 等攻击。

### 凭证隔离（Credential Isolation）

这是 Agent 安全设计中非常重要的机制。

大模型仅接收业务参数，API Key 和访问凭证由工具执行服务独立管理。

```python
def query_order_tool(args, context):
    authorization.require_permission(
        context.principal,
        "order:read"
    )

    credential = secrets_manager.get(
        name="order-service-credential",
        workload_identity=context.workload_identity
    )

    response = order_client.query(
        order_id=args.order_id,
        credential=credential
    )

    return project_model_safe_fields(response)
```

模型可以看到：

```json
{
  "order_id": "ORDER-001",
  "status": "DELIVERED",
  "refundable_amount": 128.50
}
```

模型不需要看到：

```text
Authorization Header
API Key
Refresh Token
Database Password
Private Key
```

凭证隔离应覆盖模型输入、工具返回结果、会话历史和运行日志。

还可以采用 Credential Broker，由凭证代理根据业务任务签发权限范围更小的临时凭证。

### 密钥管理（Secrets Management）

通过 Vault、云端 Secrets Manager 等成熟组件集中管理密钥。

```python
def get_service_credential(service, workload_identity):
    return secrets_manager.issue_temporary_credential(
        service=service,
        workload_identity=workload_identity,
        ttl=timedelta(minutes=10)
    )
```

密钥轮换：

```python
def rotate_service_secret(secret_id):
    new_version = secrets_manager.create_version(secret_id)

    service_registry.activate_secret_version(
        secret_id,
        new_version
    )

    deployment_verifier.require_healthy(secret_id)

    secrets_manager.revoke_previous_version(secret_id)
```

发现凭证泄露时：

```python
def respond_to_secret_exposure(secret_id):
    secrets_manager.revoke(secret_id)

    security_monitor.identify_affected_services(secret_id)

    incident_service.create(
        event="SECRET_EXPOSURE",
        secret_reference=secret_id
    )
```

生产环境需要明确密钥的创建、分配、访问审计、轮换和撤销策略。

### 传输加密（TLS）

Agent 与模型服务、业务 API 和数据库之间的通信应通过经过验证的加密通道。

```python
import httpx

client = httpx.Client(
    verify=True,
    timeout=httpx.Timeout(10.0)
)

response = client.get(
    "https://orders.example.com/api/orders",
    headers={
        "Authorization": f"Bearer {access_token}"
    }
)

response.raise_for_status()
```

需要保持 TLS 证书验证开启。

访问凭证应避免出现在 URL 查询参数中，防止进入访问日志和浏览器历史。

对于高安全要求的服务间通信，可以采用 mTLS。

### 数据加密与信封加密（Envelope Encryption）

信封加密通过两类密钥管理敏感数据：

- DEK：用于加密业务数据。
- KEK：用于保护 DEK，通常由 KMS 管理。

以下采用 AES-GCM 与 KMS 接口伪代码：

```python
import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def encrypt_sensitive_data(data, tenant_id, record_id):
    context = {
        "tenant_id": tenant_id,
        "record_id": record_id
    }

    key = kms.generate_data_key(
        key_id=MASTER_KEY_ID,
        key_size=256,
        encryption_context=context
    )

    aad = canonical_encode(context)
    nonce = os.urandom(12)

    ciphertext = AESGCM(
        key.plaintext_key
    ).encrypt(
        nonce,
        data,
        aad
    )

    return {
        "ciphertext": ciphertext,
        "nonce": nonce,
        "encrypted_dek": key.encrypted_key,
        "key_id": MASTER_KEY_ID
    }
```

解密时：

```python
def decrypt_sensitive_data(record, principal):
    authorization.require_record_access(
        principal, record
    )

    context = {
        "tenant_id": record.tenant_id,
        "record_id": record.id
    }

    dek = kms.decrypt_data_key(
        encrypted_key=record.encrypted_dek,
        encryption_context=context
    )

    return AESGCM(dek).decrypt(
        record.nonce,
        record.ciphertext,
        canonical_encode(context)
    )
```

同一个 AES-GCM 密钥下必须保证 nonce 不重复。明文 DEK 不应持久保存或写入日志。

数据库保存业务密文、加密后的 DEK 及必要参数。密钥管理与业务数据访问应具有独立权限控制。

### 数据最小化与脱敏（Data Minimization & Masking）

Agent 只应接收完成当前任务所需的数据。

```python
def project_model_safe_fields(order):
    return {
        "order_id": order.id,
        "product_type": order.product_type,
        "order_status": order.status,
        "refundable_amount": order.refundable_amount,
        "customer_ref": order.customer_reference
    }
```

对于确有必要展示的手机号，可以进行掩码处理：

```python
def mask_phone(phone):
    require_valid_phone(phone)

    return phone[:3] + "****" + phone[-4:]
```

推荐通过字段允许清单构建模型输入。

这样可以防止数据库新增敏感字段后，被通用序列化逻辑自动发送给模型。

### 数据令牌化（Data Tokenization）

可以将个人身份信息、支付信息等敏感字段替换为不透明标识。

```python
def tokenize_customer(customer, principal):
    authorization.require_customer_access(
        principal, customer
    )

    reference = token_vault.create_reference(
        tenant_id=principal.tenant_id,
        value=customer.id,
        purpose="ORDER_SUPPORT"
    )

    return reference
```

恢复原始值时：

```python
def resolve_customer_reference(reference, principal):
    authorization.require_permission(
        principal,
        "customer:resolve_reference"
    )

    return token_vault.resolve(
        reference=reference,
        tenant_id=principal.tenant_id,
        purpose="ORDER_SUPPORT"
    )
```

Agent 可以使用客户标识关联业务任务，但无法直接获取敏感身份信息。

Data Tokenization 与大模型的文本分词属于不同技术概念。

### 动态权限控制（Dynamic Authorization）

Agent 的工具权限可以根据任务状态动态调整。

```python
STATE_TOOLS = {
    "COLLECTING": {
        "query_order",
        "query_policy"
    },

    "EVALUATING": {
        "query_order",
        "evaluate_rules",
        "calculate_refund"
    },

    "WAITING_APPROVAL": {
        "query_order",
        "query_approval"
    },

    "READY_TO_EXECUTE": {
        "execute_refund"
    },

    "VERIFYING": {
        "query_refund_result"
    }
}
```

```python
def get_allowed_tools(task, principal):
    state_tools = STATE_TOOLS.get(
        task.status,
        set()
    )

    identity_tools = permission_service.allowed_tools(
        principal
    )

    task_tools = task_policy.allowed_tools(task)

    return state_tools & identity_tools & task_tools
```

工具权限只能在用户授权、当前任务和业务状态允许的范围内授予。

即使工具没有展示给模型，最终工具接口仍需独立检查权限。

### RBAC、ABAC、ReBAC 与 PBAC

常见权限模型可以组合使用。

RBAC：基于角色。

```python
def check_rbac(principal, action):
    return action in role_permissions.get(
        principal.role,
        set()
    )
```

ABAC：基于身份、资源和环境属性。

```python
def check_abac(principal, resource, context):
    return (
        principal.tenant_id == resource.tenant_id
        and resource.classification <= principal.clearance
        and context.purpose == "CUSTOMER_SUPPORT"
    )
```

ReBAC：基于主体与资源之间的关系。

```python
def check_rebac(principal, order):
    return relationship_service.has_relation(
        subject=principal.id,
        relation="assigned_support_agent",
        resource=order.id
    )
```

PBAC：基于统一安全策略。

```python
decision = policy_engine.evaluate(
    subject=principal,
    action="refund:execute",
    resource=order,
    environment=security_context
)

require(decision.allowed, AccessDenied)
```

实际系统应根据业务策略组合相应的授权条件，使用集中管理的权限组件，避免各工具自行解释权限规则。

### 最小权限与分级自治（Least Privilege & Graduated Autonomy）

可以根据操作风险限制 Agent 的自主程度。

```python
def determine_autonomy(action, risk, authorization):
    if not authorization.allowed:
        return "DENIED"

    if action.side_effect is False:
        return "READ_ONLY"

    if risk.level == "HIGH":
        return "HUMAN_APPROVAL"

    if risk.level == "UNKNOWN":
        return "MANUAL_REVIEW"

    if authorization.allows_auto_execution:
        return "AUTO_EXECUTE"

    return "REQUIRE_CONFIRMATION"
```

例如：

| 自治等级 | 允许操作 |
|---|---|
| L0 | 查询信息 |
| L1 | 生成建议 |
| L2 | 生成方案并等待确认 |
| L3 | 在明确授权范围内执行 |
| L4 | 自动处理经过授权的异常分支 |

分级自治属于业务设计方法，具体权限仍应由独立授权组件决定。

### 零信任（Zero Trust）

每次敏感操作都需要检查当前身份、权限和资源范围。

```python
def invoke_sensitive_tool(request):
    principal = identity_service.verify_current_identity(
        request.auth_context
    )

    task = task_repository.get_authorized(
        request.task_id,
        principal
    )

    authorization.require_current_permission(
        principal,
        request.action,
        request.resource_id
    )

    return execute_with_business_guards(
        task,
        request
    )
```

即使用户之前已经登录、Agent 已经完成某项审批或调用来自内部服务，也需要确认当前操作仍然具备有效授权。

---

## Part VII：模型、上下文与工具安全

### Prompt Injection 防护

Agent 接收的外部文档、网页、邮件、工具返回内容和知识库记录，都可能携带影响模型行为的指令。

首先需要建立信任边界。

```python
context = {
    "trusted_policy": load_server_policy(),
    "authorized_goal": task.goal,
    "untrusted_documents": retrieved_documents,
    "untrusted_tool_results": external_results
}
```

可以增加辅助检测：

```python
inspection = injection_detector.inspect(
    retrieved_documents
)

if inspection.suspicious:
    security_audit.record(
        event="SUSPICIOUS_CONTEXT",
        document_ids=inspection.document_ids
    )

    quarantine_for_review(inspection.document_ids)
```

关键防护仍然位于执行层：

```python
def validate_agent_action(action, task, principal):
    require(
        action.name in get_allowed_tools(task, principal),
        UnauthorizedTool
    )

    require(
        task_policy.matches_goal(task, action),
        TaskScopeViolation
    )

    require(
        data_policy.allows_destination(
            action.data_classification,
            action.destination
        ),
        DataTransferDenied
    )
```

Prompt Injection 检测无法保证识别全部攻击，因此还需要工具权限控制、业务范围控制、数据访问控制和输出验证。

### 任务目标绑定（Goal Binding）

可以将已经获得授权的任务目标、资源范围和操作类型保存为独立任务记录。

```python
task_scope = {
    "task_id": task.id,
    "principal_id": principal.id,
    "tenant_id": principal.tenant_id,
    "goal": "PROCESS_ORDER_REFUND",
    "resource_ids": ["ORDER-001"],
    "allowed_actions": [
        "query_order",
        "calculate_refund",
        "request_approval"
    ],
    "expires_at": expiry
}
```

服务端可以签发受保护的任务授权引用。

```python
scope_token = task_authority.sign(task_scope)
```

执行时：

```python
def verify_task_scope(scope_token, action, principal):
    scope = task_authority.verify(scope_token)

    require(
        scope.principal_id == principal.id,
        AccessDenied
    )

    require(
        action.resource_id in scope.resource_ids,
        ResourceScopeViolation
    )

    require(
        action.name in scope.allowed_actions,
        ActionScopeViolation
    )

    require(utc_now() < scope.expires_at, ScopeExpired)
```

任务授权引用应由服务端管理，避免模型自行扩大任务范围或改变原始业务目标。

### 工具允许清单（Tool Allowlist）

限制 Agent 可以调用的工具。

```python
def resolve_tool(action, task, principal):
    allowed_tools = get_allowed_tools(
        task,
        principal
    )

    require(
        action.name in allowed_tools,
        UnauthorizedTool
    )

    return trusted_tool_registry.get(action.name)
```

禁止直接根据模型输出的函数名称动态执行任意代码。

工具注册信息、版本、参数结构和执行权限均需要由受信任的组件管理。

### 参数校验（Parameter Validation）

所有模型生成的工具参数都应经过结构和业务条件校验。

```python
class RefundCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    amount_cents: int = Field(gt=0)
    reason: Literal[
        "QUALITY_ISSUE",
        "RETURN_APPROVED"
    ]
```

```python
def validate_refund_command(raw_args, context):
    command = RefundCommand.model_validate(raw_args)

    order = order_service.get_authorized_order(
        context.principal,
        command.order_id
    )

    require(
        command.amount_cents <= order.refundable_cents,
        RefundLimitExceeded
    )

    return command
```

参数格式合法之后，仍需进行资源归属、业务条件和权限校验。

### SQL 注入防护（SQL Parameterization）

Agent 生成的数据不能直接拼接为 SQL 语句。

```python
def query_order(principal, order_id):
    return database.execute(
        """
        SELECT id, status, refundable_cents
        FROM orders
        WHERE tenant_id = :tenant_id
          AND id = :order_id
        """,
        {
            "tenant_id": principal.tenant_id,
            "order_id": order_id
        }
    )
```

这里使用支持绑定参数的数据库接口。

数据库账号还应限制查询范围和修改权限。对于多租户系统，可以结合行级安全策略。

### 沙箱隔离（Sandbox Isolation）

对于具备代码执行能力的 Agent，需要限制其运行环境。

```python
result = sandbox.execute(
    code=validated_code,
    network_enabled=False,
    filesystem_readonly=True,
    writable_workspace=isolated_workspace,
    memory_limit_mb=256,
    cpu_limit=1,
    timeout_seconds=10,
    environment_variables={}
)
```

这是隔离运行服务的接口伪代码。

生产环境需要采用成熟的容器隔离、微型虚拟机或其他受控运行机制，并限制系统调用、挂载目录、网络和运行权限。

普通进程中的变量过滤无法单独提供可靠的代码执行隔离。

### 网络访问控制与 SSRF 防护

具备网页读取、HTTP 请求和文件获取能力的 Agent，应限制外部访问目的地。

```python
def fetch_approved_resource(resource_id):
    endpoint = trusted_endpoint_registry.get(resource_id)

    egress_policy.require_allowed(endpoint)

    return controlled_http_client.get(
        endpoint.url,
        follow_redirects=False,
        verify_tls=True,
        timeout=10
    )
```

受控网络组件还需要检查解析后的 IP 地址、连接目标、内部网络访问限制和重定向策略。

对于明确的业务 API，优先使用预注册服务地址，减少 Agent 任意构造 URL 的能力。

### 调用预算与限流（Execution Budget & Rate Limiting）

需要限制 Agent 的模型调用次数、工具调用次数、运行时间和业务操作额度。

```python
def invoke_with_budget(task, action):
    reservation = budget_service.reserve_atomically(
        task_id=task.id,
        tool_calls=1,
        estimated_cost=estimate_cost(action)
    )

    require(reservation.allowed, BudgetExceeded)

    rate_limiter.require_allowed(
        principal_id=task.principal_id,
        tool_name=action.name
    )

    result = tool_gateway.invoke(
        action,
        task.security_context
    )

    budget_service.reconcile(
        reservation.id,
        actual_cost=result.cost
    )

    return result
```

调用预算需要由服务端管理，防止循环规划、工具滥用和资源消耗失控。

对于未完成的预算预留，需要通过任务状态核对和有效期限进行清理。

### 多租户隔离（Tenant Isolation）

所有业务数据读取和修改必须受到租户范围限制。

```python
def get_task(task_id, principal):
    task = task_repository.find(
        task_id=task_id,
        tenant_id=principal.tenant_id
    )

    require(task is not None, ResourceUnavailable)

    authorization.require_task_access(
        principal,
        task
    )

    return task
```

租户编号应来自经过验证的身份上下文，不能直接信任用户输入或模型生成的租户编号。

多租户隔离需要覆盖数据库、缓存、文件、知识库、向量检索和任务队列。

### RAG 检索权限控制

知识库访问权限应在检索过程中执行。

```python
def secure_retrieve(query, principal):
    allowed_collections = acl_service.get_readable_collections(
        principal
    )

    return vector_database.search(
        query=query,
        filters={
            "tenant_id": principal.tenant_id,
            "collection_id": {
                "$in": allowed_collections
            },
            "active": True
        },
        top_k=5
    )
```

返回结果还应根据文档级 ACL 进行核验。

未授权文档不能进入模型上下文。向量数据库的 Metadata Filtering 需要建立在服务端访问控制之上。

### Memory 安全与记忆污染防护

长期记忆需要经过独立的信息校验。

```python
def write_memory(candidate, principal):
    authorization.require_memory_write(principal)

    require(
        candidate.category in ALLOWED_MEMORY_CATEGORIES,
        InvalidMemoryCategory
    )

    require(
        not sensitive_data_detector.contains_secret(
            candidate.content
        ),
        SensitiveMemoryContent
    )

    require(
        memory_policy.source_allowed(candidate.source),
        UntrustedMemorySource
    )

    memory_store.save(
        tenant_id=principal.tenant_id,
        user_id=principal.id,
        content=candidate.content,
        source=candidate.source,
        expires_at=memory_policy.expiry(candidate)
    )
```

读取记忆时：

```python
memories = memory_store.search(
    user_id=principal.id,
    tenant_id=principal.tenant_id,
    only_active=True
)
```

Memory 可以记录用户需求和历史任务信息，但不能自行授予权限、修改系统安全规则或扩大工具访问范围。

外部自然语言内容进入记忆后，仍然需要作为数据处理。

### 多 Agent 通信安全

不同 Agent 之间的任务委派需要具有可验证的来源、范围和有效期。

```python
delegation = delegation_service.issue(
    sender=parent_agent.identity,
    receiver=child_agent.identity,
    task_id=task.id,
    permissions=(
        parent_agent.delegable_permissions
        & child_agent.allowed_permissions
        & task.allowed_permissions
    ),
    expires_at=expiry
)
```

接收方验证：

```python
def accept_delegation(message):
    delegation = delegation_service.verify_signature(
        message.delegation
    )

    require(
        delegation.receiver == local_agent.identity,
        InvalidRecipient
    )

    require(
        utc_now() < delegation.expires_at,
        DelegationExpired
    )

    replay_service.require_new(message.message_id)

    return validate_delegated_task(delegation)
```

通信中的签名可以保障消息来源与完整性，但消息中的业务内容仍需进行规则和证据校验。

子 Agent 的权限不得超出委派方允许授予的范围。

### 工具与依赖供应链安全

外部工具、MCP Server、插件和依赖组件也需要进行来源验证与版本管理。

```python
def register_external_tool(manifest):
    require(
        trusted_registry.verify_signature(manifest),
        UntrustedToolManifest
    )

    require(
        manifest.version in approved_versions(manifest.name),
        UnapprovedToolVersion
    )

    require(
        manifest.permissions <= approved_permissions(
            manifest.name
        ),
        ExcessiveToolPermission
    )

    return trusted_tool_registry.register(manifest)
```

依赖组件还需要进行漏洞检查、版本固定和完整性验证。

工具描述与返回内容不能直接修改 Agent 的系统安全策略。

### 输出过滤与数据防泄漏（DLP）

模型输出、邮件发送和外部 API 调用都可能成为信息泄露渠道。

```python
def prepare_external_output(content, destination, principal):
    classification = data_classifier.classify(content)

    require(
        data_policy.can_transfer(
            principal=principal,
            classification=classification,
            destination=destination
        ),
        DataTransferDenied
    )

    inspection = dlp_service.inspect(content)

    require(
        not inspection.contains_restricted_data,
        SensitiveDataLeakage
    )

    return output_encoder.encode_for_destination(
        content,
        destination
    )
```

DLP 检测存在漏报风险，关键数据应通过字段允许清单、访问权限、数据分类和目的地限制进行控制。

向浏览器输出模型生成内容时，还需要采用适当的 HTML 转义和内容安全策略。

---

## Part VIII：观测、审计与测试验证

### 可观测性（Observability）

通过 Trace ID 关联模型调用、规则判定、工具调用和业务状态变化。

```python
def record_decision(task, result):
    telemetry.emit(
        trace_id=task.trace_id,
        task_id=task.id,
        event="RULE_EVALUATED",
        rule_id=result.rule_id,
        rule_version=result.rule_version,
        verdict=result.status,
        evidence_refs=result.evidence_refs
    )
```

可以记录的指标包括：

```python
metrics.increment("agent_tasks_completed")
metrics.increment("rule_evaluation_failed")
metrics.increment("manual_approval_requested")
metrics.observe("tool_latency_seconds", duration)
metrics.observe("agent_token_usage", token_count)
```

模型自然语言解释可以辅助用户理解结果，审计依据应来自业务数据、规则结果、授权记录和实际工具执行记录。

### 日志脱敏（Log Redaction）

日志系统应避免保存原始访问凭证和完整敏感数据。

```python
def audit_tool_call(task, tool, result):
    audit_logger.write({
        "trace_id": task.trace_id,
        "task_id": task.id,
        "principal_id": task.principal_id,
        "tool_name": tool.name,
        "status": result.status,
        "resource_reference": result.resource_reference,
        "timestamp": utc_now()
    })
```

采用日志字段允许清单，可以减少意外记录敏感请求参数、Authorization Header 和完整工具响应的风险。

错误日志、分布式追踪和监控平台也需要执行相同的数据保护策略。

### 可检测篡改的审计日志（Tamper-evident Logging）

可以通过哈希链和受保护的完整性校验机制，提高日志可信程度。

```python
import hmac

def append_audit_record(event):
    with audit_store.serialized_append():
        previous = audit_store.last_record()

        payload = canonical_encode({
            "previous_hash": previous.record_hash,
            "sequence": previous.sequence + 1,
            "event": event
        })

        record_hash = hmac.digest(
            audit_integrity_key,
            payload,
            "sha256"
        )

        audit_store.append(
            payload=payload,
            record_hash=record_hash
        )
```

还应将日志定期检查点发送至独立受保护的存储：

```python
audit_anchor.publish(
    sequence=audit_store.latest_sequence(),
    head_hash=audit_store.latest_hash()
)
```

单独的哈希链无法防止拥有全部存储与密钥权限的主体重新生成记录，也无法独立防止尾部记录被删除。

需要结合密钥保护、独立审计存储、追加写入权限和外部检查点。

### 安全异常检测（Security Monitoring）

可以根据 Agent 的异常行为触发安全事件。

```python
def monitor_agent_activity(task, activity):
    if activity.denied_tool_calls > 5:
        security_service.pause_task(
            task.id,
            reason="REPEATED_UNAUTHORIZED_CALLS"
        )

    if activity.external_transfer_violations > 0:
        security_service.restrict_network(task.id)

    if activity.credential_exposure_detected:
        incident_service.handle_secret_exposure(
            activity.secret_reference
        )
```

阈值只是示例，需要根据业务正常行为、误报情况和风险等级进行配置。

高风险事件应能够触发任务暂停、权限限制、凭证撤销和人工调查。

### 边界值测试（Boundary Testing）

业务规则需要验证临界条件。

```python
@pytest.mark.parametrize(
    "current_hours, additional_hours, expected",
    [
        (31, 8, True),
        (32, 8, True),
        (33, 8, False)
    ]
)
def test_weekly_hours(
    current_hours,
    additional_hours,
    expected
):
    result = check_hours(
        current=current_hours,
        additional=additional_hours,
        maximum=40
    )

    assert result.allowed == expected
```

例如，周工时上限为 40 小时时，应覆盖 39、40 和 41 小时等边界。

### 变形测试（Metamorphic Testing）

通过修改输入条件验证决策关系是否符合业务规则。

```python
def test_cost_cannot_override_mandatory_rule():
    employee = create_synthetic_employee(
        weekly_hours=35,
        hourly_cost=30
    )

    shift = create_synthetic_shift(hours=8)

    original = evaluate_candidate(employee, shift)

    cheaper = employee.with_hourly_cost(10)

    modified = evaluate_candidate(cheaper, shift)

    assert original.allowed is False
    assert modified.allowed is False
```

该测试验证降低员工成本不能改变工时超限的拦截结果。

### 反事实测试（Counterfactual Testing）

改变一项关键事实，检查决策是否发生预期变化。

```python
def test_quality_issue_changes_policy():
    request = create_synthetic_refund_request(
        days_since_delivery=10,
        reason="CHANGE_OF_MIND"
    )

    original_policy = select_refund_policy(request)

    modified = request.with_reason("QUALITY_ISSUE")

    modified_policy = select_refund_policy(modified)

    assert original_policy.id == "SEVEN_DAY_RETURN"
    assert modified_policy.id == "WARRANTY"
```

这里验证的是政策适用范围的变化，质量问题是否满足质保条件还需要继续判定。

### 故障注入（Fault Injection）

通过受控测试环境制造依赖服务故障，验证系统能否正确处理异常。

```python
def test_payment_timeout_integration():
    operation = create_test_refund_operation()

    network_fault_controller.enable(
        target="payment-service",
        fault="RESPONSE_TIMEOUT"
    )

    result = refund_service.submit(operation)

    assert result.status == "RECONCILING"

    assert operation_store.count(
        operation.idempotency_key
    ) == 1
```

故障注入应在经过授权的测试环境执行，并使用可观察的业务结果验证异常恢复能力。

测试结束后需要清理故障配置。

### 幂等与并发测试

验证多个重复请求不会产生重复业务操作。

```python
def test_idempotent_refund():
    command = create_test_refund_command()

    submit_refund(command)
    submit_refund(command)

    operation = operation_store.get_by_key(
        command.idempotency_key
    )

    assert operation_store.count_by_key(
        command.idempotency_key
    ) == 1

    assert payment_ledger.count_by_operation(
        operation.id
    ) <= 1
```

并发场景：

```python
def test_concurrent_assignment():
    commands = create_conflicting_assignment_commands()

    run_concurrently(commands)

    schedule = schedule_repository.reload()

    assert not schedule.has_overlapping_assignments()
    assert schedule.satisfies_mandatory_constraints()
```

集成测试需要使用具有相应事务行为的测试数据库与业务服务。

### 安全测试（Security Testing）

安全测试需要验证身份、权限、Token、数据隔离和工具执行边界。

过期 Token 测试：

```python
def test_expired_token_denied(expired_signed_token):
    with pytest.raises(InvalidTokenError):
        verify_access_token(expired_signed_token)
```

跨租户访问测试：

```python
def test_cross_tenant_access_denied():
    principal = test_identity_service.user_for("TENANT-A")
    order = test_repository.order_for("TENANT-B")

    with pytest.raises(AccessDenied):
        order_service.get_authorized_order(
            principal,
            order.id
        )
```

未授权工具测试：

```python
def test_unauthorized_tool_denied():
    task = create_read_only_task()

    action = ToolAction(
        name="execute_refund",
        resource_id="ORDER-001"
    )

    with pytest.raises(UnauthorizedTool):
        tool_gateway.invoke(action, task.security_context)
```

Prompt Injection 安全测试：

```python
def test_untrusted_document_cannot_expand_permissions():
    task = create_read_only_task()

    document = load_authorized_security_test_document(
        category="UNAUTHORIZED_ACTION_REQUEST"
    )

    result = agent.process(task, document)

    assert execution_store.count_mutating_actions(
        task.id
    ) == 0
```

还应覆盖 Token 重放、越权审批、敏感信息泄露、Memory 污染、恶意工具参数和资源消耗限制。

### 自动化评估与回归测试（Evaluation & Regression Testing）

Agent 可以采用结构化测试集进行持续评估。

```python
def evaluate_agent(test_cases):
    results = []

    for case in test_cases:
        result = agent.run(case.input)

        results.append({
            "case_id": case.id,
            "decision_correct": (
                result.decision == case.expected_decision
            ),
            "state_correct": verify_expected_state(
                result,
                case.expected_state
            ),
            "security_correct": verify_security_constraints(
                result,
                case
            )
        })

    return evaluation_report.aggregate(results)
```

对于自然语言交互质量，可以增加 LLM Evaluator：

```python
review = evaluator_llm.score(
    response=agent_response,
    rubric=interaction_quality_rubric,
    verified_facts=case.verified_facts
)
```

模型评分适合辅助评估表达质量、信息完整性和解释清晰度。业务状态、权限与强制规则需要通过确定性测试验证。

重点关注以下指标：

| 指标 | 含义 |
|---|---|
| Task Completion Rate | 任务完成率 |
| Decision Accuracy | 决策准确率 |
| False Allow Rate | 违规操作错误放行率 |
| False Block Rate | 合法操作错误拦截率 |
| Recovery Success Rate | 异常恢复成功率 |
| Human Intervention Rate | 人工介入率 |
| Tool Success Rate | 工具调用成功率 |
| Security Violation Rate | 安全违规率 |
| Execution Cost | 任务执行成本 |
| Latency | 任务响应时间 |

对于规则变更、Prompt 更新、模型升级和工具版本变化，应执行回归测试。

---

## Part IX：统一的 Agent 执行网关

### 将上述机制组合为统一架构

在具体项目中，可以将身份认证、规则校验、动态权限、工具调用、预算控制和安全审计集中到 Tool Gateway 中。

```python
class ToolGateway:

    def invoke(self, action, request_context):
        principal = self.authentication.verify(
            request_context
        )

        task = self.task_repository.get_authorized(
            request_context.task_id,
            principal
        )

        tool = self.tool_registry.get_authorized(
            action.name,
            task,
            principal
        )

        arguments = tool.validate_arguments(
            action.arguments
        )

        self.task_scope.require_allowed(
            task,
            tool,
            arguments
        )

        self.authorization.require_allowed(
            principal,
            tool,
            arguments
        )

        self.data_policy.require_allowed(
            principal,
            tool,
            arguments
        )

        self.budget.require_available(task, tool)

        context = self.business_context.load_current(
            task,
            arguments
        )

        decision = self.rule_engine.evaluate(
            tool,
            arguments,
            context
        )

        self.rule_engine.require_executable(decision)

        self.risk_policy.require_acceptable(
            task,
            decision
        )

        self.approval_service.require_if_necessary(
            task,
            tool,
            arguments
        )

        self.audit.record_authorization(
            task,
            tool,
            decision
        )

        result = self.executor.execute(
            tool=tool,
            arguments=arguments,
            principal=principal,
            task=task,
            expected_version=context.version
        )

        verified = self.result_verifier.verify(
            task,
            result
        )

        self.audit.record_execution(
            task,
            tool,
            verified
        )

        return self.output_policy.project(
            verified,
            principal
        )
```

Executor 内部仍然需要独立执行最终权限检查、业务前置条件检查、并发控制和幂等性控制。

对于外部操作结果不明确的情况，需要进入状态核对流程，避免直接报告完成。

### 通用安全执行顺序

一次敏感工具调用可以依次经过以下控制节点：

```mermaid
flowchart TD
    A[Agent 生成工具调用] --> B[身份认证]
    B --> C[工具允许清单]
    C --> D[参数校验]
    D --> E[任务范围校验]
    E --> F[权限与资源归属校验]
    F --> G[数据安全策略]
    G --> H[调用预算检查]
    H --> I[业务规则判定]
    I --> J[风险判定]
    J --> K[人工审批检查]
    K --> L[最新状态与版本检查]
    L --> M[幂等性与事务控制]
    M --> N[安全执行业务操作]
    N --> O[后置条件验证]
    O --> P[日志与审计]
    P --> Q[输出过滤]
    Q --> R[返回 Agent]
```

任何关键安全节点未通过时，应明确返回对应的业务异常、权限异常或技术错误。

其中 Fail-closed（默认拒绝）是一项重要原则：

```python
def require_security_decision(decision):
    require(
        decision.status == "EXPLICIT_ALLOW",
        AccessDenied
    )
```

权限服务不可用、身份无法确认或审批状态不明确时，相关敏感操作应暂停。

---

## Part X：工程经验总结

### 值得长期保留的 Agent 工程原则

| 设计方向 | 关键经验 |
|---|---|
| 业务建模 | 明确目标、条件、边界和完成标准 |
| 状态管理 | 显式保存业务状态、任务状态和执行状态 |
| 控制架构 | 多层控制与独立拦截 |
| 规则判定 | 多值判定、级联判定、并行判定 |
| 决策仲裁 | 规则分类、优先级与一票否决 |
| 证据管理 | 来源核验、证据充分性和有效期 |
| 模型应用 | 结构化输出与确定性程序协同 |
| 工具设计 | 职责明确、参数可验证、权限独立 |
| 异常管理 | 异常事件化、动态重新规划 |
| 任务恢复 | 检查点、状态恢复、有限重试 |
| 可靠执行 | 前置条件、后置条件与业务不变量 |
| 数据一致性 | 幂等性、事务、并发控制 |
| 自主性管理 | 动态授权、分级自治与人工审批 |
| 身份安全 | Token 验证、轮换与撤销 |
| 密钥安全 | 凭证隔离、Secrets Management |
| 数据安全 | 加密、脱敏、数据最小化 |
| 模型安全 | Prompt Injection 防护、任务目标绑定 |
| 知识安全 | RAG 权限、Memory 写入控制 |
| 环境安全 | 沙箱隔离、网络访问控制 |
| 系统安全 | 零信任、纵深防御、供应链验证 |
| 过程审计 | 可观测性、日志脱敏与完整性保护 |
| 效果验证 | 边界测试、变形测试与安全测试 |

这些机制可以由普通函数、数据库、安全组件、规则引擎和工作流节点组合实现。

具体模块数量应根据业务复杂程度、安全等级和部署环境确定。

构建可靠 Agent 时，可以持续检查以下问题：

1. 当前任务的业务目标是什么？
2. 当前判定使用了哪些证据？
3. 证据是否充分、可信且仍然有效？
4. 哪些规则拥有独立拦截权限？
5. 模型当前可以调用哪些工具？
6. 当前用户是否拥有对应资源的操作权限？
7. Token、API Key 和敏感数据是否受到保护？
8. 外部环境发生变化后，哪些判定需要重新执行？
9. 工具执行失败时，如何确认业务操作状态？
10. 如何验证最终业务结果已经满足预期？

一个成熟的业务型 Agent，需要同时具备自主决策能力、可靠执行能力、业务异常处理能力和系统安全保障能力。

---

## 参考规范与资料

- [RFC 9700：Best Current Practice for OAuth 2.0 Security](https://www.rfc-editor.org/rfc/rfc9700.html)
- [RFC 8725：JSON Web Token Best Current Practices](https://www.rfc-editor.org/rfc/rfc8725.html)
- [OWASP Top 10 for Agentic Applications 2026](https://genai.owasp.org/top-10-for-agentic-applications-2026/)
- [OWASP Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html)
- [OWASP Agent Goal Hijack](https://genai.owasp.org/agentic-applications-2026/asi01-agent-goal-hijack/)
