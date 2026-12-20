# 550. 游戏玩法分析 IV

中等 · 数据库 · [原题](https://leetcode.cn/problems/game-play-analysis-iv/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../549/README.md) · [下一题](../551/README.md)

求首次登录后的第二天仍有登录记录的玩家占比，保留两位小数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/game-play-analysis-iv/submissions/764164271/) | 15/15 | 452 ms | 43.65% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/game-play-analysis-iv/submissions/764164343/) | 15/15 | 356 ms | 41.82% | 77 MB | 15.15% |

</div>

## 每位玩家只检查首日后的那一天

先计算每个玩家首次登录日，再按玩家和首日加一天匹配活动表。首次记录表左连接后统计匹配比例。

### 为什么成立

玩家和日期组成联合主键，符合条件的每个玩家只会匹配一条记录。左连接保留全部玩家作为分母。

时间复杂度为 `哈希分组和匹配期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

后来任意两天连续登录都不能取代首次登录和次日。只登录一次的玩家也在分母内。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH first_day AS (
    SELECT player_id, MIN(event_date) AS first_login
    FROM Activity
    GROUP BY player_id
)
SELECT ROUND(COUNT(a.player_id)::numeric / NULLIF(COUNT(*), 0), 2) AS fraction
FROM first_day AS f
LEFT JOIN Activity AS a
    ON a.player_id = f.player_id AND a.event_date = f.first_login + 1;
```

### Pandas

```python
import pandas as pd


def gameplay_analysis(activity: pd.DataFrame) -> pd.DataFrame:
    day = pd.to_datetime(activity.event_date)
    first = day.groupby(activity.player_id).transform("min")
    total = activity.player_id.nunique()
    hit = int((day == first + pd.Timedelta(days=1)).sum())
    return pd.DataFrame(
        {"fraction": [((200 * hit + total) // (2 * total)) / 100 if total else None]}
    )
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
