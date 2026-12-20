# 184. 部门工资最高的员工

中等 · 数据库 · [原题](https://leetcode.cn/problems/department-highest-salary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../183/README.md) · [下一题](../185/README.md)

列出各部门最高薪员工及对应的部门名和工资。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/department-highest-salary/submissions/764163070/) | 14/14 | 257 ms | 38.75% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/department-highest-salary/submissions/764163136/) | 14/14 | 458 ms | 5.03% | 76.2 MB | 28.05% |

</div>

## 计算部门最高工资再匹配全部并列员工

先按部门编号计算最高工资，将部门编号和最高值一起匹配回原员工记录，最后补充部门名。

### 为什么成立

一个员工符合要求当且仅当其工资等于所在部门最大值。匹配原表会保留所有并列第一的人。

时间复杂度为 `哈希分组和连接期望 O(n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

部门名可能重复，按编号分组。没有员工的部门不输出。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH highest AS (
    SELECT departmentId, MAX(salary) AS top_pay
    FROM Employee
    GROUP BY departmentId
)
SELECT d.name AS "Department", e.name AS "Employee", e.salary AS "Salary"
FROM highest AS h
JOIN Employee AS e ON e.departmentId = h.departmentId AND e.salary = h.top_pay
JOIN Department AS d ON d.id = h.departmentId;
```

### Pandas

```python
import pandas as pd


def department_highest_salary(
    employee: pd.DataFrame, department: pd.DataFrame
) -> pd.DataFrame:
    top = employee.groupby("departmentId")["salary"].transform("max")
    e = employee[employee.salary == top]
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
