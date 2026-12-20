# 534. 游戏玩法分析 III

中等 · 数据库 · [原题](https://leetcode.cn/problems/game-play-analysis-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../533/README.md) · [下一题](../535/README.md)

对每位玩家的每个登录日，报告截至当天的累计游戏局数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0534.Game%20Play%20Analysis%20III/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按日期累计的分区窗口

在玩家分区中按日期排序，窗口从第一行延伸到当前行。Pandas 对同一顺序的数据做分组累计和。

### 为什么成立

窗口每移动一步只增加当天的局数，切换玩家时分区重置，恰好对应各自的历史累计。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

没有登录记录的日期不补行。设备切换不重置累计值。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT player_id, event_date,
       SUM(games_played) OVER (
           PARTITION BY player_id ORDER BY event_date
           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS games_played_so_far
FROM Activity;
```

### Pandas

```python
import pandas as pd


def running_games(activity: pd.DataFrame) -> pd.DataFrame:
    out = activity.sort_values(["player_id", "event_date"]).copy()
    out["games_played_so_far"] = out.groupby("player_id")["games_played"].cumsum()
    return out[["player_id", "event_date", "games_played_so_far"]]
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
