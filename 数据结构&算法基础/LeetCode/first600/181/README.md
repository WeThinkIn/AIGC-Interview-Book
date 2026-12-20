# 181. 超过经理收入的员工

简单 · 数据库 · [原题](https://leetcode.cn/problems/employees-earning-more-than-their-managers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../180/README.md) · [下一题](../182/README.md)

找出工资严格高于自己直属经理的员工。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/employees-earning-more-than-their-managers/submissions/764162667/) | 14/14 | 275 ms | 52.29% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/employees-earning-more-than-their-managers/submissions/764162739/) | 14/14 | 293 ms | 71.05% | 75.9 MB | 26.02% |

</div>

## 用经理编号在员工表中反查工资

给员工表两个角色，用员工的经理编号连接到经理的主键，再比较这一对工资。

### 为什么成立

每个有效经理编号只匹配一个经理，严格大于条件恰好保留需要的员工行。

时间复杂度为 `哈希匹配期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

没有经理的记录不参与比较。员工名字可能相同，不按名字去重。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT e.name AS "Employee"
FROM Employee AS e
JOIN Employee AS m ON m.id = e.managerId
WHERE e.salary > m.salary;
```

### Pandas

```python
import pandas as pd


def find_employees(employee: pd.DataFrame) -> pd.DataFrame:
    salary = employee.set_index("id")["salary"]
    higher = employee["salary"] > employee["managerId"].map(salary)
    return employee.loc[higher, "name"].to_frame("Employee")
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
