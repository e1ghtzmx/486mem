# 短期反馈如何影响下一次回复

这个独立示例用合成对话演示两种可选行为。`detail` 控制正文简短或展开，`follow_up` 控制是否加一个顺势追问。用户本轮明确要求的篇幅、禁止追问以及完成任务所必需的澄清，都优先于这两种偏好。

在仓库根目录运行下面的命令。

~~~powershell
python -m examples.reply_bias
~~~

命令只生成回复计划，使用临时 SQLite 数据库，并在本地对照。下表的三个函数可用于接入自己的模型提供方。

| 函数 | 用途 |
| --- | --- |
| `load_cases()` | 读取 `reply_bias_cases.json`。 |
| `build_trials(store, cases)` | 用 `MemoryStore` 为每个场景、条件和随机种子生成一个计划。 |
| `model_messages(trial["case"]["current"], trial["plan"], required=trial["case"]["required"])` | 把当前消息和计划转成通用消息列表，交给模型适配器。预期输出包含 `answer` 和 `follow_up`。`required` 可选，指定每个条件都要保留的原有用语。 |

场景用 `id` 标识。`dimension` 和 `direction` 指定反馈影响哪项行为及方向，`feedback` 是原话，`current` 是本轮请求。`required` 记录正文必须逐字保留的用语。本轮只需澄清时，这些用语放在唯一的澄清问题里。`detail_mode` 和 `followup_mode` 可固定本轮明确要求的行为，例如必须回答一句或必须澄清指代。

上述命令使用宿主预先标注的反馈。宿主将 `actor: "user"` 和 `reply_bias` 写入 `metadata`，后者用 `1` 或 `-1` 表示多一点或少一点。偏移量每 30 分钟减半，满 2 小时失效。

每组对照使用完全相同的当前消息和本地抽样种子。`removed` 没有录入上一轮反馈，`recent` 把同一条反馈设为 5 分钟前，`older` 设为 70 分钟前。外接模型做对照时，完全相同的消息列表复用同一次 API 返回。本地种子用于复现回复计划，模型生成由提供方控制。这些合成场景适合核对计划如何变化以及模型是否遵守计划。用户反馈在真实对话中的影响需要另外验证。

## 从用户原话识别反馈

`memory_framework.reply_feedback` 提供原话识别、校验和衰减逻辑，`examples.reply_feedback` 用其做离线回放。识别和回复生成可复用同一个模型。识别输入包含原话，以及用于解释指代的上一轮对话。模型先识别整句意图，再为两个维度分别给出类别、方向和原话引文。原型额外检查明示限于某个话题的引文。单纯要求先接住话或顺势追问时，正文篇幅保持中性。同一句话里明确提出的篇幅要求仍可生效。

| 类别 | 在跨话题回复中的行为 |
| --- | --- |
| `temporary` | 沿用原示例的偏移量，30 分钟减半，2 小时失效。 |
| `lasting` | 同一会话范围内保持固定偏移。 |
| `none` | 沿用通常的回复计划。只改某一条答案、未获认可的转述、单纯夸赞和仅适用于特定主题的偏好都在这里处理。 |

用 `feedback_messages(utterance, prior_user=..., prior_assistant=...)` 构造识别请求，将返回的 JSON 对象交给 `parse_feedback(result, utterance)`。有效反馈需要附上一段逐字匹配的用户原话。校验失败时应记录错误并跳过这条标注。逐字匹配只校验证据出处，归属、否定和时间范围仍由模型判断。

用户引用别人的接法后，如果明确认同并承诺今后聊天也采用，按长期偏好处理，证据保留引文和用户自己的承诺。转述本身保持中性，当日的临时认可沿用短期规则。

本轮允许选择是否追问时，用 `model_messages(current, plan, required=..., draft_optional=True)` 一次生成正文和候选追问，再用 `select_followup(reply, plan.follow_up, required=...)` 检查必留词并决定是否展示候选追问。两种计划共用草稿，省略追问时保留原正文。本轮要求不追问或必须澄清时，按本轮指定的模式生成。漏词会抛出 `ValueError`，宿主可在显示前要求模型按指定字段重写。

用 `port_legacy_case` 转换原有用例的对照标签，`load_feedback_cases()` 加载额外的 24 条合成场景，覆盖引用、单次改稿、用户改主意和根据前文识别反馈等情况。在临时数据库内，用 `build_recognized_trials(store, cases, recognized_by_case)` 生成移除、5 分钟和 70 分钟三组配对计划。识别只用用例里的 `feedback` 与可选前文，`expected` 用于计分。`model_messages` 仍只接收本轮内容和计划，当前的明确要求和必要澄清优先。该实验每个场景只选取一条早先反馈。
