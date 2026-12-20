# 511. 游戏玩法分析 I

简单 · 数据库 · [原题](https://leetcode.cn/problems/game-play-analysis-i/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../510/README.md) · [下一题](../512/README.md)

为每位玩家返回首次登录日期。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/game-play-analysis-i/submissions/764164101/) | 12/12 | 442 ms | 81.36% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/game-play-analysis-i/submissions/764164158/) | 12/12 | 311 ms | 36.06% | 76.5 MB | 11.75% |

</div>

## 按玩家聚合最早日期

以玩家编号为分组键，对每组登录日期取最小值。

### 为什么成立

日期的最小值就是该玩家所有已记录登录中的第一天，设备编号和游玩局数不会改变这个定义。

时间复杂度为 `哈希分组期望 O(n)`，辅助空间为 `O(u)，u 为玩家数，Pandas 分组索引另占 O(n)`。

### 边界条件

游戏局数为零也表示已经登录。不要按设备再拆组。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT player_id, MIN(event_date) AS first_login
FROM Activity
GROUP BY player_id;
```

### Pandas

```python
import pandas as pd


def game_analysis(activity: pd.DataFrame) -> pd.DataFrame:
    return (
        activity.groupby("player_id", as_index=False)["event_date"]
        .min()
        .rename(columns={"event_date": "first_login"})
    )
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
