# 178. 分数排名

中等 · 数据库 · [原题](https://leetcode.cn/problems/rank-scores/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../177/README.md) · [下一题](../179/README.md)

按分数降序列出每一条成绩及其并列不跳号的排名。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/rank-scores/submissions/764162391/) | 11/11 | 477 ms | 10.71% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/rank-scores/submissions/764162452/) | 11/11 | 288 ms | 35.94% | 75.6 MB | 26.29% |

</div>

## 用稠密排名处理并列分数

以分数降序为窗口顺序，为每个不同分数分配连续的排名。最外层再明确指定排序方向。

### 为什么成立

稠密排名只在分数变化时增加一，相同分数的多行都保留，下一档排名也连续。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

普通行号会拆开并列项，普通排名函数可能跳号，均与本题要求不同。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT score, DENSE_RANK() OVER (ORDER BY score DESC) AS rank
FROM Scores
ORDER BY score DESC;
```

### Pandas

```python
import pandas as pd


def order_scores(scores: pd.DataFrame) -> pd.DataFrame:
    s = scores["score"].sort_values(ascending=False)
    return pd.DataFrame(
        {"score": s, "rank": s.rank(method="dense", ascending=False).astype(int)}
    )
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
