# 176. 第二高的薪水

中等 · 数据库 · [原题](https://leetcode.cn/problems/second-highest-salary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../175/README.md) · [下一题](../177/README.md)

找出不同工资中的第二高值，不存在时也要返回一行空值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/second-highest-salary/submissions/764162158/) | 10/10 | 455 ms | 6.83% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/second-highest-salary/submissions/764162213/) | 10/10 | 284 ms | 28.91% | 75.1 MB | 28.78% |

</div>

## 排除所有最高值后再求最大值

先找全体最高工资，第二次只考察工资严格小于这个值的员工，取其中最大值。

### 为什么成立

一次排除所有并列第一，剩余工资最高的一档恰好排名第二。聚合空集会给出一个空值。

时间复杂度为 `O(n)`，辅助空间为 `SQL 可只保留聚合值，Pandas 筛选占 O(n)`。

### 边界条件

全员同薪、只有一行或空表时都不能返回零行。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT MAX(salary) AS "SecondHighestSalary"
FROM Employee
WHERE salary < (SELECT MAX(salary) FROM Employee);
```

### Pandas

```python
import pandas as pd


def second_highest_salary(employee: pd.DataFrame) -> pd.DataFrame:
    s = employee["salary"]
    lower = s[s < s.max()]
    return pd.DataFrame({"SecondHighestSalary": [lower.max() if len(lower) else None]})
```

## 本地复核

PostgreSQL 通过 2 + 2 组、Pandas 通过 2 + 2 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
