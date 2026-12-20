# 512. 游戏玩法分析 II

简单 · 数据库 · [原题](https://leetcode.cn/problems/game-play-analysis-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../511/README.md) · [下一题](../513/README.md)

找出每位玩家首次登录时所用的设备。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0512.Game%20Play%20Analysis%20II/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按玩家取最早一行

让同一玩家的记录按日期升序排列，使用 PostgreSQL 的 DISTINCT ON 保留每组首行。Pandas 先按日期排序，再按玩家编号去重。

### 为什么成立

玩家与日期共同唯一确定原记录，第一行的设备和最早日期属于同一次登录。

时间复杂度为 `无合适索引时 O(n log n)`，辅助空间为 `排序最多 O(n)`。

### 边界条件

不能直接对设备编号取最小值。当天游戏局数为零的登录仍要参与比较。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT DISTINCT ON (player_id) player_id, device_id
FROM Activity
ORDER BY player_id, event_date;
```

### Pandas

```python
import pandas as pd


def first_device(activity: pd.DataFrame) -> pd.DataFrame:
    ordered = activity.sort_values("event_date")
    return ordered.drop_duplicates("player_id")[["player_id", "device_id"]]
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
