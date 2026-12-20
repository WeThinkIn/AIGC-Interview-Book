# 574. 当选者

中等 · 数据库 · [原题](https://leetcode.cn/problems/winning-candidate/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../573/README.md) · [下一题](../575/README.md)

返回唯一获得最多选票的候选人姓名。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0574.Winning%20Candidate/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 先计票再查询姓名

先只在选票表按候选人编号统计票数，确定票数最多的编号后回查姓名。

### 为什么成立

每条选票只属于一个编号，分组计数即实际票数。唯一胜者保证首个最大组正确。

时间复杂度为 `常见哈希聚合和取首项计划下 O(v+c)，v 张票、c 名候选人`，辅助空间为 `O(c)`。

### 边界条件

姓名可能重复，应当按候选人编号统计。未获票者无需出现在分组表。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT name
FROM Candidate
WHERE id = (
    SELECT candidateId
    FROM Vote
    GROUP BY candidateId
    ORDER BY COUNT(*) DESC
    LIMIT 1
);
```

### Pandas

```python
import pandas as pd


def election_winner(candidate: pd.DataFrame, vote: pd.DataFrame) -> pd.DataFrame:
    winner = vote["candidateId"].value_counts().idxmax()
    return candidate.loc[candidate["id"] == winner, ["name"]]
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
