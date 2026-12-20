# 584. 寻找用户推荐人

简单 · 数据库 · [原题](https://leetcode.cn/problems/find-customer-referee/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../583/README.md) · [下一题](../585/README.md)

找出没有推荐人或推荐人编号不为二的客户。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/find-customer-referee/submissions/764164673/) | 19/19 | 258 ms | 53.55% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/find-customer-referee/submissions/764164749/) | 19/19 | 303 ms | 42.04% | 75.6 MB | 14.49% |

</div>

## 用可处理空值的不等比较排除指定推荐人

用能区分空值的比较排除推荐人恰好是二的记录，Pandas 取编号二的成员关系的补集。

### 为什么成立

目标集合是由二推荐的所有客户的补集。空值与具体编号二不同，因此也要保留。

时间复杂度为 `O(n)`，辅助空间为 `SQL 流式扫描 O(1)，Pandas 掩码 O(n)`。

### 边界条件

普通 SQL 的不等比较遇到空值会得到未知，不能单独用它完成筛选。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT name
FROM Customer
WHERE referee_id IS DISTINCT FROM 2;
```

### Pandas

```python
import pandas as pd


def find_customer_referee(customer: pd.DataFrame) -> pd.DataFrame:
    return customer.loc[~customer.referee_id.isin([2]), ["name"]]
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
