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

场景用 `id` 标识。`dimension` 和 `direction` 指定反馈影响哪项行为及方向，`feedback` 是原话，`current` 是本轮请求。`required` 记录正文应保留的内容，可用于输出检查。`detail_mode` 和 `followup_mode` 可固定本轮明确要求的行为，例如必须回答一句或必须澄清指代。

示例只使用宿主明确标注为用户反馈的事件。宿主将 `actor: "user"` 和 `reply_bias` 写入 `metadata`，后者用 `1` 或 `-1` 表示多一点或少一点。偏移量每 30 分钟减半，满 2 小时失效。

每组对照使用完全相同的当前消息和本地抽样种子。`removed` 没有录入上一轮反馈，`recent` 把同一条反馈设为 5 分钟前，`older` 设为 70 分钟前。外接模型做对照时，完全相同的消息列表复用同一次 API 返回。本地种子用于复现回复计划，模型生成由提供方控制。这些合成场景适合核对计划如何变化以及模型是否遵守计划。用户反馈在真实对话中的影响需要另外验证。
