# 569. 员工薪水中位数

困难 · 数据库 · [原题](https://leetcode.cn/problems/median-employee-salary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../568/README.md) · [下一题](../570/README.md)

按公司返回位于薪水中间位置的一名或两名员工的完整记录。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0569.Median%20Employee%20Salary/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按公司定位中间名次

先按薪水、编号排序，同时取得组内行号和人数。用整除算出左右两个中间名次，再筛选对应行。

### 为什么成立

奇数人数时两个名次相等。偶数人数时它们相邻，因而可以直接取出中间两行。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

同薪时按编号打破平局。题目要员工明细，不能只输出薪水平均数。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH ranked AS (
    SELECT id, company, salary,
           ROW_NUMBER() OVER (PARTITION BY company ORDER BY salary, id) AS pos,
           COUNT(*) OVER (PARTITION BY company) AS size
    FROM Employee
)
SELECT id, company, salary
FROM ranked
WHERE pos BETWEEN (size + 1) / 2 AND (size + 2) / 2;
```

### Pandas

```python
import pandas as pd


def median_salary(employee: pd.DataFrame) -> pd.DataFrame:
    ordered = employee.sort_values(["company", "salary", "id"])
    group = ordered.groupby("company")
    size = group["id"].transform("size")
    pos = group.cumcount() + 1
    return ordered.loc[
        pos.between((size + 1) // 2, (size + 2) // 2), ["id", "company", "salary"]
    ]
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
