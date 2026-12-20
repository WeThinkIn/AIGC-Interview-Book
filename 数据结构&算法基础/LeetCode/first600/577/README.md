# 577. 员工奖金

简单 · 数据库 · [原题](https://leetcode.cn/problems/employee-bonus/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../576/README.md) · [下一题](../578/README.md)

列出奖金低于一千或没有奖金记录的员工。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/employee-bonus/submissions/764164554/) | 21/21 | 464 ms | 21.43% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/employee-bonus/submissions/764164611/) | 21/21 | 364 ms | 30.39% | 76.1 MB | 16.18% |

</div>

## 左连接后同时检查金额和空值

以雇员表为起点左连接奖金表，结果中保留金额低于阈值的行以及未匹配到奖金的行。

### 为什么成立

左连接让没有奖金的人仍占一行。数值比较不会把空值自动当作零，因此需要独立的空值判断。

时间复杂度为 `哈希连接期望 O(n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

金额恰好为一千时排除。若提前在连接条件排除高额奖金，会把这些人错误地保留为空值。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT e.name, b.bonus
FROM Employee AS e
LEFT JOIN Bonus AS b ON b.empId = e.empId
WHERE b.bonus < 1000 OR b.bonus IS NULL;
```

### Pandas

```python
import pandas as pd


def employee_bonus(employee: pd.DataFrame, bonus: pd.DataFrame) -> pd.DataFrame:
    data = employee[["empId", "name"]].merge(bonus, how="left", on="empId")
    return data.loc[data.bonus.isna() | (data.bonus < 1000), ["name", "bonus"]]
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
