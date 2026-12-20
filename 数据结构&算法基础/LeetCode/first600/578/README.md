# 578. 查询回答率最高的问题

中等 · 数据库 · [原题](https://leetcode.cn/problems/get-highest-answer-rate-question/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../577/README.md) · [下一题](../579/README.md)

比较每个问题的回答次数与展示次数之比，平局时取最小问题编号。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0578.Get%20Highest%20Answer%20Rate%20Question/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 条件计数与有理数比值

分别统计两种动作，用数值除法计算回答率，再按比率降序和编号升序取第一行。Pandas 先让分组索引升序，取最大值时保留首项。

### 为什么成立

每条日志只贡献给对应动作的计数，跳过行为不会扩大分母。第二排序键实现相同比率的确定选择。

时间复杂度为 `哈希聚合并取首项时约 O(n)，排序分组时 O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

重复日志按出现次数计入。没有展示的组无法计算比率，应剔除，避免整数截断和除零。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT question_id AS survey_log
FROM SurveyLog
GROUP BY question_id
HAVING COUNT(*) FILTER (WHERE action = 'show') > 0
ORDER BY (COUNT(*) FILTER (WHERE action = 'answer'))::numeric
       / (COUNT(*) FILTER (WHERE action = 'show')) DESC,
         question_id
LIMIT 1;
```

### Pandas

```python
import pandas as pd


def highest_answer_rate(survey_log: pd.DataFrame) -> pd.DataFrame:
    counts = (
        survey_log.assign(
            shown=survey_log["action"].eq("show"),
            answered=survey_log["action"].eq("answer"),
        )
        .groupby("question_id")[["shown", "answered"]]
        .sum()
    )
    counts = counts[counts["shown"] > 0]
    rates = counts["answered"] / counts["shown"]
    return pd.DataFrame({"survey_log": rates.nlargest(1).index})
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
