# 175. 组合两个表

简单 · 数据库 · [原题](https://leetcode.cn/problems/combine-two-tables/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../174/README.md) · [下一题](../176/README.md)

返回每个人的姓名、城市和州，地址缺失时保留该人的记录。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/combine-two-tables/submissions/764162016/) | 8/8 | 427 ms | 14.20% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/combine-two-tables/submissions/764162093/) | 8/8 | 287 ms | 45.73% | 75.9 MB | 18.86% |

</div>

## 以人员表为左表保留没有地址的人

按人员编号左连接地址表，只投影名、姓和两项地址字段。

### 为什么成立

左连接为每个匹配地址生成一行，未匹配的左表行也会得到一行空地址，因此不会遗漏人员。

时间复杂度为 `哈希连接期望 O(n+m+r)，r 为输出行数`，辅助空间为 `O(n+m)，不计结果`。

### 边界条件

同一个人可能有多个地址，不能提前按人员编号去重。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT p.firstName AS "firstName", p.lastName AS "lastName", a.city, a.state
FROM Person AS p
LEFT JOIN Address AS a ON a.personId = p.personId;
```

### Pandas

```python
import pandas as pd


def combine_two_tables(person: pd.DataFrame, address: pd.DataFrame) -> pd.DataFrame:
    return person.merge(address, on="personId", how="left")[
        ["firstName", "lastName", "city", "state"]
    ]
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
