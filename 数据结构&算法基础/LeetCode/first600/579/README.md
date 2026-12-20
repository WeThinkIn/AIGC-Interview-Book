# 579. 查询员工的累计薪水

困难 · 数据库 · [原题](https://leetcode.cn/problems/find-cumulative-salary-of-an-employee/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../578/README.md) · [下一题](../580/README.md)

对每位员工除最近月份外的工作月，给出当月及前两个自然月的工资合计。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0579.Find%20Cumulative%20Salary%20of%20an%20Employee/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按月份数值滑动的三个月窗口

窗口按月份值取前两个月到当月。单独提取各员工最后工作月，在外层过滤并排序。Pandas 用员工和月份的联合索引查询前两个月。

### 为什么成立

范围窗口只纳入月份值相差至多二的行。缺月没有对应记录，自然贡献零，最晚月份也不会进入更早月份的窗口。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

上两条工资记录可能跨过多个自然月。只有一个工作月的员工不产生输出。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH totals AS (
    SELECT id, month,
           SUM(salary) OVER (
               PARTITION BY id ORDER BY month
               RANGE BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS salary,
           MAX(month) OVER (PARTITION BY id) AS last_month
    FROM Employee
)
SELECT id, month, salary
FROM totals
WHERE month < last_month
ORDER BY id, month DESC;
```

### Pandas

```python
import pandas as pd


def cumulative_salary(employee: pd.DataFrame) -> pd.DataFrame:
    base = employee.set_index(["id", "month"])["salary"]
    out = employee.loc[
        employee["month"] != employee.groupby("id")["month"].transform("max")
    ].copy()
    for shift in (1, 2):
        index = pd.MultiIndex.from_arrays([out["id"], out["month"] - shift])
        out["salary"] += base.reindex(index, fill_value=0).to_numpy()
    return out[["id", "month", "salary"]].sort_values(
        ["id", "month"], ascending=[True, False]
    )
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
