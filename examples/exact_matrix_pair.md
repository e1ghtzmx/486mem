# 本地精确回查

两个常驻的 Python 3.11.16 进程绑定到同一逻辑核，NumPy 为 1.26.4。用 12 道题交错调用两版的公开 `MemoryBridge.acall_tool`，第二轮交换先后顺序。初次查询使用已经建好索引的新进程。查询编码和配权使用相同的冻结结果。这里的时间从发起查询算到返回八条原话。

| 同场对照 | 每版请求数 | 旧版 P50 / P95 | 本版 P50 / P95 |
| --- | ---: | ---: | ---: |
| GitHub main `314f773`，暖查询 | 24 | 576 / 620 ms | 84 / 97 ms |
| 上一紧凑版 `988bb5e`，暖查询 | 24 | 409 / 431 ms | 73 / 83 ms |
| 上一紧凑版，每次先写一条新用户消息再回查 | 12 | 717 / 745 ms | 137 / 151 ms |

相对上一紧凑版，四个新进程的首次回查中位数由 430 降至 225 毫秒。写入用户消息后，计时包含让新增档案进入检索的工作，写入消息本身单独计时。向量来源于 48 种旧事的扩展负载。远程配权、现场编码、事实核对和最终聊天答复另计。

main 对照先核对全部源事件、发生时间和归一化向量的摘要，两个进程各自使用对应版本格式的 SQLite 副本。25 对 main 对照和 40 对紧凑版对照均核对两路排名和分数、融合排名、待审顺序及最终八条原话。48 条原始档案另用 `exact_index_replay.py` 回放动态配权。新增的数值对照使用 3,072 个相异向量，第八、九名相差 3.33 × 10⁻¹⁶，比较前八、排除首名后的前八和前二十。[配对摘要与逐次耗时](exact_matrix_result.json)

用 `exact_index_load.py` 生成两个原生格式的测试库及冻结向量。以下命令在支持 CPU 亲和性的 Windows 或 Linux 运行，库路径用各版本自己的预建副本。脚本在临时目录再次复制数据库。

```text
python examples/exact_matrix_pair.py --baseline MAIN_CHECKOUT --candidate NEW_CHECKOUT --adapter-root NEW_CHECKOUT --baseline-db MAIN_DB --db NEW_DB --vectors VECTORS_JSON --cold 1 --warm 24 --inserts 0 --skip-near-ties --out main-pair.json
python examples/exact_matrix_pair.py --baseline COMPACT_CHECKOUT --candidate NEW_CHECKOUT --db NEW_DB --vectors VECTORS_JSON --cold 4 --warm 24 --inserts 12 --out compact-pair.json
```
