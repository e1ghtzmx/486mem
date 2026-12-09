# 486mem

486mem 是一个通用对话记忆库。接入方提供角色、用户、互动和反馈，模型通过同一份握手协议回查证据、提出记忆变更，并判断何时搭话。

核心用 Python 3.11 标准库和一个 SQLite 文件。应用内导入即可运行，模型接收普通 JSON；更换模型或接入其他语言时，适配这份 JSON 契约即可。示例只包含合成数据。

## 更新记录

后续每次更新，在同一提交或合并请求中将日期、具体改动和验证结果写在本节顶部，保留以往条目。

### 2026-12-08 · 给原话核验器直接提供两路候选

需要按相关度排序时，继续用默认回查。宿主已经有原话核验器时，可用 `for_review="direct"` 接收关键词与做法检索的去重候选，让核验器自行提名和检查。两路各查一次。原话、范围和时间仍由框架核对，审查前不登记为模型已读。

DeepSeek Flash 配对实验中，六道查原话题都找回了指定经历，到证据获准的中位时间从 4.71 秒降至 3.25 秒。另用小小昴的写稿和终审核对两题：钥匙挂钩从 6.76 秒降到 4.31 秒，书市交班从 7.05 秒降到 4.67 秒，每题少一次模型调用，两种路径最终引用同一条原话。计时到可朗读文稿，使用合成档案和冻结的上游查询。借做法题中，直达和动态配权各漏了一条不同的反例，宿主继续用动态配权和独立反例补查。[12 题的配对结果](examples/direct_evidence_result.json)

### 2026-12-08 · 加速本地精确回查

大批量查询使用 SQLite 映射读取可见原话的做法向量。安装了 NumPy 时，框架分块计算相似度，再用原算法复核可能进入前列的候选。仅有 Python 标准库的宿主仍可运行。两种路径都返回精确分数，并按事件 ID 处理并列。

在同机、单核、同一批 3,072 条档案和 12 题上，相对 GitHub main 的 `314f773`，公开回查接口返回八条原话的暖查询 P95 从 620 毫秒降到 97 毫秒。两版使用同一组冻结查询向量及固定配权，计时止于取回原话。48 条原始档案通过动态配权的冻结回放。[逐项结果与复现方式](examples/exact_matrix_pair.md)

### 2026-12-08 · 真实模型回查逐题交错计时

用同一批 3,072 条档案和 12 题交错测量了首版索引与紧凑版。DeepSeek Flash 实时改写及配权，本地 Jina 编码，每版 24 个正式请求。上版与紧凑版的端到端 P95 分别为 11.18 秒和 10.40 秒。同题同轮比较，紧凑版平均少用 812 毫秒，其中配权请求平均少用 831 毫秒，本地检索和桥接平均多用 34 毫秒。上次 6.84 秒对应的匿名提问题，本轮交换顺序后快慢反转，两轮最大的分项差都在配权。[历史样本、12 题分项与原始记录](examples/exact_live_pair.md)

### 2026-12-08 · 缩小精确检索索引，降低历史导入与首查开销

每条做法只持久化一份精确归一化向量。关键词倒排使用整数编号，写入同一条原话的多个词项可共用一次 SQL。实时消息仍逐条持久化。已有整批历史的宿主可以通过 `store.record_events(scope, events)` 按原顺序导入，每批一次事务，失败时整批回滚。

原 48 条档案、12 题的两路前八分数和顺序逐位一致，6 条成功经验与 6 条反例全部保留。3,072 条档案的新库从 63.80 缩至 35.02 MiB，同场逐条导入从 128.33 降至 95.63 秒，导入后首查从 33.72 降至 11.61 秒。相同历史按每批 64 条导入需要 4.51 秒。三版按题交错测量，紧凑版暖查询 P95 比原始版低 22.5%，与首版索引相差 1.2%。升级时请先停止使用旧词法布局的进程。旧库释放的页可复用，物理大小取决于是否整理文件。[写入分项、逐题回放、同场性能和旧库升级](examples/exact_index_benchmark.md)

### 2026-12-08 · 增量关键词索引与精确做法向量复用

对话原话在写入时更新关键词倒排索引，做法向量在首次归一化后可跨进程复用。旧 SQLite 库按需补索引，已有向量可以直接升级。两路继续在各自的完整可见范围内独立召回，再由模型配权。

原 48 条档案、12 题逐位回放，关键词与做法向量的前八 ID、分数、顺序全部一致，保住 6 条成功经验和 6 条反例。3,072 条合成档案上，本地暖查询 P95 从 641 降至 431 毫秒，真实配权的检索端到端 P95 从 3.63 降至 3.42 秒。代价是导入从 12.81 增至 31.44 秒，完整库从 14.01 增至 63.80 MiB。[逐题名次、冷启动、旧库升级与延迟采样](examples/exact_index_benchmark.md)

### 2026-12-08 · 引用可见性和结构化回查

普通回复和主动搭话在 `run_turn` 出口都核对本轮展示过的证据。只展示编号的旧事须先补读，展示了部分原话时，引文必须落在实际展示的部分。开启归因报告可以查看这些编号。自行驱动模型的宿主可用 `validate_decision(..., context=..., exchanges=..., extra_candidates=...)` 提交真实展示过的上下文、工具结果及额外候选。

结构化回查按批读取证据，只为排入前列的记忆计算关联数。100 条共用原话的习惯记忆取前 5 条，SQLite 读取语句从 201 条降到 7 条。216 组新旧回查的完整有序结果一致。

### 2026-11-30 · 0.4.2 跨轮指代与最终回复的动作核对

前面已经选定一件事，再说“这次”就接着它聊。若有两件旧事都说得通，助手会用各自的原话列出选项，只问一句；用户选了“第二个”，便按提问时的顺序接回原请求。同一段消息里提过多件事时，可用所选的原话片段定位其中一件。普通续聊、复述这件事和去其他经历中借做法，分别按用户当下的意思处理。

写回复时，各段档案原话与模型概括分开传入。最终正文里的具体动作要能由它引用的那条原话支持。例如，“两个人在接点挤在一起”可以转述；要说他们当时跳跃，还需要这段经历记下跳跃。日语证据回复在翻译后核对，交付使用核准的同一段文字。

DeepSeek Flash 在原 48 条档案、12 题上保住了全部 6 条成功经验和 6 条失败反例，6 道查原话题的最终引用也全部正确。12 组跨轮指代对照、1 组夹有更早旧事的练琴对照、11 组中日文措辞与动作对照均通过。[逐题答复、反例和测量边界](examples/experience_reference_benchmark.md)

### 2026-11-30 · 0.4.1 借做法时单独核对失败经历

匿名纸条和冷藏标签这两条失败经历，在旧版两路融合中都排第一。首批审核各采纳了一条成功经验就结束了。现在，借做法时如果已有成功经验、还缺失败反例，宿主会从本次已经召回的其余原话里再核对一次，包括首批看过但未获准的记录。补查最多追加一条有原话支持的失败经历，保留原先核准的每条经验及其用途。

原 48 条档案、12 题复测，6 道查原话仍全部排第一，6 条成功经验全部保留，真实反例由 4/6 增至 6/6。撤掉两条正确反例后，两题均保留成功经验且未接受替代反例。独立审查中，书市交接那句「没有把订书收走」也按当场纠正的要求核准为成功。六道借做法题的最终短答均提到了正确的成功和失败经历。回查回复超过宿主的朗读字数时会重新写短，再按最终正文标注来源。[逐题证据与对照](examples/formal_recall_benchmark.md#两条遗漏发生在哪里)

### 2026-11-30 · 0.4.0 做法向量与动态混合回查

查旧经历时，正式接口现在可以同时按原话和做法找候选。两段经历即使没有共同关键词，也能通过各自的做法向量建立联系。模型看过两路实际候选后，为本题决定融合比例。`weight` 继续表示单条结构化记忆的重要性。小小昴沿用原话校验，先核对前八条，需要时再核对同次检索的剩余候选。

沿用 48 条档案和 12 题，6 道查原话的目标全部排第一。6 道跨话题题，旧回查有 1 条进前三、2 条进前八，动态混合有 3 条进前三、5 条进前八。分批核对后 6 条成功经验全部找回，保留 4 条真实失败反例，失败或干扰项误作成功经验为 0。一次配权返回不合规，按实际回退策略计分。[逐题名次、反例与复现命令](examples/formal_recall_benchmark.md)

### 2026-11-29 · QQ 语音助手接入

小小昴已在私聊和群聊的回复入口接入下方的证据核对。用户可以查一次旧事的经过、评估一个点名的旧办法，或比较两段经历的做法。评估旧办法时，若要声称原记录支持本轮所求的成效，宿主会再用结果原话单独核对。跨群只使用用户授权共享的文字。

宿主 93 项回归测试通过。DeepSeek Flash 走真实回复入口、使用临时记录测试六个场景，首轮通过五个。余下一条及另测的跨话题类比都在纠正多余 JSON 字段后，通过了原有引文和归因校验。宿主已经连上 QQ 网关，测试没有向用户发消息。

### 2026-11-29 · 查原话与借用旧经验

候选记忆筛选示例现在按用途核对证据。查原话时，只核对所查经历自身的记录，书市交班时有人当场指出错误的细节得以保留。借用旧经验时，还要核对它实际改善了什么。匿名表单能证明原先沉默的人也参与了，能否减少工作中断仍缺少证据。

DeepSeek Flash 在同一批 12 题、三组固定候选上复测，每组查原话命中 6/6，借用成功做法命中 5/6。原有 19 条反向测试全部拦截。各组漏掉的经验及原始引文见[复测记录](examples/candidate_rerank.md#当场纠错和匿名表单的用途)。

## 本地运行

在本目录运行下面的命令，需要 Python 3.11 或更高版本。

~~~powershell
python -B -X utf8 -m examples.demo
python -B -X utf8 -m unittest discover -s tests -v
~~~

示例使用一个排练助手和一个编程辅导助手，展示一次评价如何成为暂存观察、明确表达的偏好如何生效，以及模型怎样提交基于共同经历的主动开场。示例数据库位于临时目录，运行结束后自动清理。

从本目录安装后即可在自己的 Python 环境导入。

~~~powershell
python -m pip install .
~~~

## 接入顺序

1. **确定范围。** 宿主用已经核验的身份构造 `Scope(tenant, assistant, user, conversation)`。同一个 SQLite 文件可以承载多个用户和角色。四项全部匹配才共享这个范围内的原话和记忆。切换模型时沿用同一范围。
2. **记录观察。** 宿主将实际收到的消息、工具结果、发言机会、实际发出的回复或用户反馈交给 `store.record_event(...)`。每条事件使用稳定的 `event_id` 和带时区的时间。用 `related_to` 关联机会、发出的开场和后续反馈。用于生成发言的原文证据通过 `metadata.used_evidence_ids` 追踪。
3. **打开模型会话。** `bridge.open_turn(scope, event_id, persona=..., language=...)` 返回协议版本、触发事件、角色资料、语言、可用习惯、工具和决策结构的 JSON Schema，以及模型使用说明。宿主把这些交给自己选定的模型，将工具参数从模型适配到通用结构。
4. **执行工具调用。** 模型调用的工具由宿主转交给 `bridge.call_tool(scope, event_id, name, arguments)`。范围来自宿主，事件 ID 来自当前调用。模型可以回查证据、提出修改建议。
5. **检查搭话决策。** `bridge.validate_decision(scope, event_id, decision)` 检查 `speak`、`wait` 或 `skip`。主动决策使用引用 ID 时，校验还需要实际展示给模型的上下文和工具结果。宿主处理实际发送、去重、授权和发送回执。反馈记录应指向实际发出的开场，发送失败或无人回应由宿主按观测结果记录。

`bridge.run_turn(scope, event_id, model, persona=..., language=...)` 也可以代为完成第 3 至 5 步。接入方提供同步回调 `model(context, exchanges)`，负责用所选模型生成以下两类结果之一。

- 请求工具时返回 `{"tool_calls": [{"name": "memory_recall", "arguments": {"query": "排练"}}]}`。下一轮回调会在 `exchanges` 里收到对应调用和结果，工具失败会带错误信息。
- 给出决策时返回 `{"decision": {"action": "speak", "reply": "……"}}`。桥接层会先做协议校验再返回决策。

默认最多执行四轮工具调用。离线示例用一个简单回调演示回查、开场与反馈，接真实模型时替换该回调即可。

需要审计时，传入 `include_attribution=True` 获取 `{decision, attribution: {seen_evidence_ids, used_evidence_ids}}`。默认直接返回校验通过的决策。`seen_evidence_ids` 包括近期摘录、工具实际返回的证据，以及候选记忆带回的证据 ID。模型声明使用的每条证据须有本轮可见的来源文本。主动开场的 `experience_quote` 须出现在所引用来源的可见文本中。宿主自行管理异步模型调用时，把实际发送给模型的上下文和工具结果交给 `validate_decision`；自行展示过的来源可在 `extra_candidates` 中传入 `event_id` 和展示的 `text` 或 `text_excerpt`。省略上下文时，低层接口只能核对库中证据及决策条件。

宿主记录实际发出的回复时，可以把这两个列表写入 `metadata`。`seen_evidence_ids` 供审计，遗忘时按 `used_evidence_ids` 追踪这条回复的依赖。`used_evidence_ids` 反映模型声明使用的证据。

~~~python
from memory_framework import MemoryBridge, MemoryStore, Scope

store = MemoryStore("conversation-memory.sqlite3")
bridge = MemoryBridge(store)
scope = Scope("workspace-1", "learning-coach", "user-123", "session-456")

store.record_event(
    scope,
    event_id="user-message-1",
    kind="user_message",
    occurred_at="2026-11-26T17:00:00Z",
    text="以后讲代码题时，请先给结论。",
)
turn = bridge.open_turn(scope, "user-message-1", persona="耐心的编程辅导助手", language="zh")
~~~

## 握手协议

`open_turn` 将这些字段交给模型。

| 字段 | 用途 |
| --- | --- |
| `protocol_version` | 当前为 `"2"`。适配器使用本轮返回的决策结构，区分普通回复和主动搭话。 |
| `event` | 本轮触发原因和已观察的信息。事件类别包括 `user_message`、`assistant_message`、`tool_result`、`opportunity` 和 `feedback`。 |
| `recent_events` | 最多六条近期互动短摘录，带时间和证据 ID。原话和反馈元数据可按需回查。 |
| `experience_hints` | 主动机会专用，最多四条共同经历线索。空白机会附原话短摘录，模型可通过 `memory_read_evidence` 按需查看完整原话。 |
| `conversation_progress` | 当前可见的话题进度及其原始事件 ID，供模型判断该继续、等待还是收住。 |
| `persona`、`language`、`habits` | 宿主提供角色说明和场景示例，框架补入这些场景可用的已确认习惯。暂定习惯可用回查工具选择。 |
| `tools`、`decision_schema`、`instructions` | 可调用的工具、最终回答的结构，以及使用和解释结果的说明。 |

### 回查

**按原话与做法找经历。** 异步宿主可为 `MemoryBridge.acall_tool` 配置 `HybridRecall`。普通的 `call_tool` 以及结构化事实、偏好、带图关系约束的回查继续使用原有路径。通用包保持纯标准库，嵌入模型和对话模型由宿主提供。

```python
from memory_framework import HybridRecall

retriever = HybridRecall(provider)  # 在宿主的事件循环内复用
events = await bridge.acall_tool(
    scope, turn_id, "memory_recall", {"intent": "evidence", "query": "练衔接", "limit": 8},
    retriever=retriever, task="transfer",
)
# 已知一段可见旧事时，直接复用它的做法向量寻找其他经历。
neighbors = await bridge.acall_tool(
    scope, turn_id, "memory_recall", {"intent": "evidence", "limit": 8},
    retriever=retriever, task="transfer", anchor_event_id=old_event_id,
)
```

已有独立审查器的宿主在查原话时可传 `task="recall", for_review="direct"`。返回值是两路各自按名次交替取出并去重的原话，受请求的 `limit` 限制，最多 16 条。此模式跳过配权及其 `on_route` 回调。宿主在真正将原话提交给审查模型时登记已展示的 ID，写回复时另记最终用到的 ID。`for_review=True` 仍按动态配权得到审查顺序。

提供方使用稳定的 `version` 标识描述规则和编码器版本，并实现四个异步方法：

| 方法 | 返回值 |
| --- | --- |
| `describe(text)` | 对单条原话提炼 `{summary, quote}`，引文必须逐字出自原话。没有可描述做法时返回 `None`。 |
| `embed(texts)` | 每段文字一个等维、有限、非零的向量，同一空间用于档案和查询。 |
| `query(question, context, task, literal_query)` | 查原话时保留定位词；借做法时概括当前经历的具体动作与条件。 |
| `weight(question, context, task, literal_query, semantic_query, lexical, semantic)` | 看过两路真实候选后返回本次关键词占比，范围 0–1，余量分给向量路。 |

引擎在当前允许的会话和时间范围内检索用户及助手的对话事件。默认两路各取八条，按加权倒数排名融合。需要审核更宽的候选集时设置 `for_review=True, limit=16`；宿主仍需核对原文、结果与用途。`HybridRecall.search` 可查看两路排名、实际配比、索引覆盖数，并可传入 `anchor_event_id`。SQLite 在首次使用混合回查时创建缓存，只保存来源 ID、编码版本和向量或无做法标记。原文变更、抹除或删除时同步清除其派生向量。更换模型或描述规则时更新 `provider.version`。宿主可用 `index_wait` 限制冷索引等待，索引在后台继续；关闭宿主时调用 `await retriever.aclose()`。

借做法时，宿主可在原话审核后调用 `await supplement_counterexample(rows, approved, review)`（从 `memory_framework.counterexample` 导入）。`rows` 是同一次召回的候选，每条含 `event_id` 和 `text`。`review` 是异步回调，接收尚未获准的候选，按原有标准核对双方操作、实际结果与条件，可在提名提示中追加模块提供的 `COUNTEREXAMPLE_INSTRUCTION`。返回空列表，或一条含 `event_id`、`role="counterexample"`、`outcome="failure"` 的核准记录。`text` 和 `outcome_quote` 分别逐字摘自同一来源的动作与结果。已核准的反例可以用来解释适用边界，只有回复实际引用它时才记录为使用。

回调可用同模块的 `failure_fit_messages` 和 `parse_failure_fit` 对照本轮所需功能和旧事实际失效的环节。比如，字幕报警被搁置能说明集中处理有时耽误急事，要评估是否有人愿意匿名参与则需要另一段证据。若模型对成功提名给出了相反的结果判断，示例审核器支持用候选原话中的原定目标或纠正要求，对照最后实际发生的事；受到争议的原话仍须通过用途与范围核验。

处理“这次”时，可把当前问题和 `open_turn` 已展示的近期对话交给 `memory_framework.experience_reference`。模型选事件及连续原话，解析器核对 ID 和引文；宿主再按这次请求决定续聊、复述所选片段还是去别处借经验。准备交付证据回复时，`memory_framework.reply_actions.check_reply_actions` 接收最终语言的正文、引用 ID 和各自的原话，允许一次针对缺乏依据的动作进行改写并复核。两个步骤都能复用现有对话模型。

| 工具 | 模型提供什么 |
| --- | --- |
| `memory_recall` | `query` 描述找什么，`intent` 选 `current`（当前值）、`historical`（历史版本）、`evidence`（证据）或 `habit`（行为习惯）。可以补 `anchor_ids` 指向已知线索，或用 `limit` 控制返回条数。 |
| `memory_read_evidence` | 根据回查给出的证据 ID 取原话或结果，用来核对引用、纠正和历史经过。 |

`recorded_at` 是宿主获知的时间，`effective_at` 是开始生效的时间。`as_of` 可用来问某一时点的有效值；桥接层同时把可用证据限定在本轮开始时。确认暂存说法会追加版本，因此能回放“当时还是猜测，后来才确认”。

`anchor_ids` 可以指向原话、记忆或反馈事件。回查会沿已有的关系双向搜索，能由搭话找反馈，也能从反馈找回开场和原始证据。多个说法冲突时，当前值带争议标记。暂存内容保留自己的证据状态。

`memory_recall` 和 `store.recall` 还支持三个可选条件。用 `aliases` 补充最多六个同义说法，每个最多 160 字符。用带时区的 `since` 保留指定时点及之后的记录，事件按 `occurred_at` 筛选，结构化记忆按选定版本的 `recorded_at` 筛选。用 `linked_only=True` 只检索与给定 `anchor_ids` 关联的记录。如果同时给了 `query` 或 `aliases`，关联结果也要匹配其中的查询文字。

### 新增、更改、限制与遗忘

模型通过 `memory_propose` 提交 JSON 对象。下面的试听评价引用了原话的证据 ID。

~~~json
{
  "proposal_id": "p-1",
  "operation": "add",
  "kind": "observation",
  "subject": "本次试听",
  "predicate": "版本评价",
  "value": "这次的 03 更自然",
  "evidence_ids": ["message-1"]
}
~~~

| 字段 | 用法 |
| --- | --- |
| `proposal_id` | 为本次提案提供的稳定 ID。提交重试使用相同 ID。 |
| `operation` | `add` 新增，`revise` 修订内容，`prioritize` 调整权重或保留标记，`restrict` 调整主动提及限制，`forget` 遗忘。 |
| `kind` | 新增条目的性质，可以是 `fact`、`preference`、`habit`、`commitment`、`observation` 或 `progress`。 |
| `subject`、`predicate`、`value` | 谁或哪件事、修改哪项信息、这项信息是什么。用明确、能复查的表述。 |
| `evidence_ids` | 支持改动的已记录事件 ID。比如用户的实际原话、工具结果或已观察到的反馈。 |
| `memory_id`、`base_version` | 对现有条目操作前先回查，提交该条目的 ID，并用返回结果中的 `head_version` 填 `base_version`。`version` 表示当前结果所展示的版本。 |
| `relation` | 修订时说明是 `correction`（纠正旧说法）、`supersession`（新状态取代旧状态）、`conflict`（说法有冲突）还是 `unknown`（关系尚未确定）。 |
| `effective_at` | 明确知道何时生效时，以带时区的时间填写。 |
| `weight` | `add` 或 `prioritize` 可填 0–100 的整数。由模型根据上下文和证据判断，回查返回初始分数、当前分数和去重的关联条目数。 |
| `pinned` | 用户明确要求保留时，由模型在 `add` 或 `prioritize` 提议。设置和解除都需要宿主核验授权。 |

一次「这次 03 更好」适合作为暂存观察。若用户后来明确要求「以后日语默认 03」，宿主可根据实际用户事件验证提案，再通过 `store.propose(scope, proposal, event_id=..., approved=True)` 应用。模型工具提交本身会保留为暂存或返回需要确认。模型收到 `applied` 后，才能告诉用户变更已生效。看到 `stale_version` 时应重新读取条目，结合新版本调整提案。

如果已生效的偏好后来又被用户改为 04，模型先回查这条偏好，再带着返回的 ID 和版本提出修订。

~~~json
{
  "proposal_id": "p-2",
  "operation": "revise",
  "memory_id": "m-japanese-voice-default",
  "base_version": 1,
  "relation": "supersession",
  "value": "04",
  "evidence_ids": ["message-4"]
}
~~~

这里保留了「曾经用 03，后来改为 04」的历史。若用户说「我之前说错了，一开始就想用 04」，关系填 `correction`。收到竞争说法时可填 `conflict`，回查后把争议和证据一起交给模型。工具字段非法或证据无效时，宿主应把具体失败转交给模型，由它调整提案。

`restrict` 获批后可限制主动提及，也可用 `value: false` 恢复。用户问起时仍可回查。

模型给出的权重用来区分相关程度相近的候选。`initial_weight` 和 `related_memories` 都可以供模型调分，同一个关联条目只计一次。一个多年前只提过一次的细节，也可以由模型评为高权重。比如用户说“绝对不能忘那天定下的暗号”，模型可建议高分并设置 `pinned: true`。宿主确认后，后来把分数调到 0 也无法遗忘这条。

**遗忘有两条硬边界。** 被用户明确要求保留的条目返回 `pinned`；原话或其登记派生内容还被其他记忆引用时返回 `shared_evidence`。两种情况都拒绝整个遗忘动作，保留所有内容。两项都无阻碍并获宿主批准时，才清除该条的原始证据和已登记派生。外部副本和备份由接入方管理。

### 普通回复

`{"action":"speak","reply":"……"}` 是普通发言格式，可以附 `evidence_ids` 供宿主追踪。用户明确说还有下半句时返回 `{"action":"wait"}`，需要收住时返回 `{"action":"skip"}`。只有 `wait` 可附 `review_at`。

语言及语体先看用户本轮的明确要求，再看宿主的 `language` 默认值。宿主留空时读取已确认的语言习惯，最后才参考用户消息的语言。模型应在整段正文保持选定的语言与语体。寒暄、报喜和倾诉宜接住具体细节后收住。真正的指代歧义、求助缺少关键条件，或此前已经约定回访时，可以问一个具体问题。

遇到“那个”“另一项”之类的指代，先确认这轮的描述或前文的选择能否锁定唯一对象。已选定或只有一个可能对象时，直接点名接下去。前文只是列出了候选，且选择会影响下一步时，问一句包含候选名的问题，再确认操作。

### 主动搭话和反馈

宿主收到主动机会时使用专用的 `decision_schema`。如果选择开口，模型从本轮展示的 `quote_options` 中选一个 `experience_ref`，并把它所属的共同经历列入 `evidence_ids`。引用 ID 绑定当前会话范围和这次主动机会，每次以本轮展示的选项为准。下例选的是「这次用慢一点的节拍挺好。」及其所属的经历，把占位文字替换为本轮对应的 `ref`。

~~~json
{
  "action": "speak",
  "topic": "昨天排练留下的一小段",
  "reason": "共同经历明确，而且有一个新的练法可分享",
  "evidence_ids": ["rehearsal-message"],
  "experience_ref": "<本轮 quote_options 中选出的 ref>",
  "reply": "我想到一个练法。先把最容易抢拍的两小节单独慢练。"
}
~~~

`run_turn` 把被引用的经历移到 `evidence_ids` 首位，填入原文 `experience_quote`，再按原有范围、证据和时机规则校验。引用必须来自本轮已展示且已列入 `evidence_ids` 的事件。旧的 `experience_quote` 输入也可以直接提交，此时摘录必须来自模型列出的首条证据。两种输入只填一种。宿主自行管理异步调用时，使用 `bridge.validate_decision(scope, event_id, decision, context=actual_shown_context, exchanges=actual_shown_results)`，提交实际展示给模型的上下文和工具交换记录。

主动开口由宿主创建 `opportunity` 事件，提供 `metadata.allowed` 和带时区的 `metadata.expires_at`。宿主可在用户允许的时段给机会，模型自己从共同经历里找值得说的话。`speak` 的首条证据要对应实际聊过的内容；框架会核对 4–120 字的原文摘录。仅供习惯或偏好引用的记录可作补充依据。若一条原话同时包含共同经历和偏好，宿主可用 `metadata.evidence_role = "experience"` 标记。`"policy"` 标记只作为政策或许可。用户保留话题的发起权、话题已经结束或缺乏共同经历时，可直接跳过；需要延后时选择等待。

主动机会的 `text` 可以留空。框架在同一范围内回查较早的共同经历，优先给出尚未聊完的话题和已到约定回访时间的话题，跳过已结束、等用户开口或尚未到回访时间的话题。候选不足时，可以补少量尚未标记进度的旧经历。模型查阅线索后自己选择开口、等待或跳过。要续接近期窗口以外且仍可主动提起的旧话题，若没有到点的约定回访，`evidence_ids` 还需引用一条近期观察作为时机依据。

程序实际发出后再记录发言，并通过 `related_to` 关联用户反馈。回复轮数、会话长度等属于接入方记录的观察，模型结合原话解释这些反馈并提案更新习惯。

### 话题进度

话题进度与其他记忆共用版本记录，通过现有的 `memory_propose` 写入。以本轮用户明确约好的回访为例：

~~~json
{
  "proposal_id": "progress-12",
  "operation": "add",
  "kind": "progress",
  "subject": "rehearsal-message",
  "predicate": "conversation_progress",
  "value": {
    "state": "awaiting_follow_up",
    "next_step": "问灯光是否已经确认",
    "review_at": "2026-11-30T10:00:00-05:00"
  },
  "evidence_ids": ["user-agreed-check-in"]
}
~~~

`subject` 为话题原始事件的 ID。`next_step` 可选，最多 240 字符。只有用户明确约好在等待期间回访时，才在 `awaiting_follow_up` 填写带时区的 ISO 8601 `review_at`。有本轮用户消息作证的提案可直接生效。更新已有话题按普通记忆的版本协议提交。

| 状态 | 什么时候可以主动开口 |
| --- | --- |
| `unfinished` | 话题尚未结束，仍需要此刻开口的具体理由。 |
| `awaiting_follow_up` | 用户会自行带回结果时，跳过本次机会并保留等待状态。有约定的回访时间时，未到点返回等待，到点才可以考虑开口。 |
| `closed` | 话题已收尾，跳过主动开场。 |
| `do_not_revisit` | 跳过主动开场。解除这项限制需要宿主批准。 |

宿主可在后续事件的 `metadata.topic_anchor_id` 填写原始事件 ID，将它们归到同一话题。遗忘的依赖关系仍由 `used_evidence_ids` 指定。模型读取 `context.conversation_progress`，宿主在实际发送前重新校验最新进度。用户主动问起时仍可照常回查。

## 参考 spec（可修改草案）

- **目标。** 同一握手、不同角色和用户。换模型后能回查同一段共同经历，继续遵守用户明确确认的偏好，并按适用场景延续接话习惯。
- **可观察验收。** 用两个独立范围分别记录事件时，任一范围都查不到另一个范围的证据。显式修改可以变更当前值，历史查询仍能识别旧说法。未经确认的观察只能作为可能依据。有效主动机会可以返回合法发言，过期或缺证据的机会会被拦截。
- **暂定。** V1 使用精确范围隔离和本地 SQLite。宿主可选择原有文本与证据关联回查，或为对话经历配置做法向量和混合回查。跨会话授权共享、定时调度和实际发送由宿主按具体需求接入。框架本身面向可信宿主进程，外部网络部署需要宿主建立完整的认证与授权边界。
