# 185. 部门工资前三高的所有员工

困难 · 数据库 · [原题](https://leetcode.cn/problems/department-top-three-salaries/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../184/README.md) · [下一题](../186/README.md)

列出每个部门中工资处于前三个不同档位的全部员工。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/department-top-three-salaries/submissions/764163212/) | 21/21 | 275 ms | 47.17% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/department-top-three-salaries/submissions/764163276/) | 21/21 | 339 ms | 76.29% | 76.8 MB | 25.25% |

</div>

## 按部门独立计算前三档工资

按部门编号划分窗口，每个窗口内按工资降序进行稠密排名。选出名次至多三的行，再连接部门名称。

### 为什么成立

编号不同的部门独立排名。同薪者共享同一名次，前三档的所有员工都会保留。

时间复杂度为 `O(n log n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

部门不足三档工资时全部入选。不能把每组截成三行。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH ranked AS (
    SELECT name, departmentId, salary,
           DENSE_RANK() OVER (PARTITION BY departmentId ORDER BY salary DESC) AS pos
    FROM Employee
)
SELECT d.name AS "Department", e.name AS "Employee", e.salary AS "Salary"
FROM ranked AS e
JOIN Department AS d ON d.id = e.departmentId
WHERE e.pos <= 3;
```

### Pandas

```python
import pandas as pd


def top_three_salaries(
    employee: pd.DataFrame, department: pd.DataFrame
) -> pd.DataFrame:
    pos = employee.groupby("departmentId")["salary"].rank(
        method="dense", ascending=False
    )
    e = employee[pos <= 3]
    return pd.DataFrame(
        {
            "Department": e.departmentId.map(department.set_index("id").name),
            "Employee": e.name,
            "Salary": e.salary,
        }
    )
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
