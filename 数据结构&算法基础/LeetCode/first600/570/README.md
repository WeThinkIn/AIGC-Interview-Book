# 570. 至少有5名直接下属的经理

中等 · 数据库 · [原题](https://leetcode.cn/problems/managers-with-at-least-5-direct-reports/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../569/README.md) · [下一题](../571/README.md)

找出拥有至少五名直接下属的经理。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/managers-with-at-least-5-direct-reports/submissions/764164417/) | 11/11 | 448 ms | 16.30% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/managers-with-at-least-5-direct-reports/submissions/764164484/) | 11/11 | 292 ms | 52.94% | 76.7 MB | 13.63% |

</div>

## 按直接经理编号计数后反查姓名

统计每个非空经理编号在员工记录中的次数，选出满足要求的编号后再按主键查姓名。

### 为什么成立

每个员工只对自己的直属经理贡献一次，因此频次就是直接下属人数。

时间复杂度为 `哈希分组期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

间接下属不参与计数。不同经理可能同名，按编号判断才能保持独立。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT e.name
FROM Employee AS e
JOIN (
    SELECT managerId
    FROM Employee
    WHERE managerId IS NOT NULL
    GROUP BY managerId
    HAVING COUNT(*) >= 5
) AS m ON m.managerId = e.id;
```

### Pandas

```python
import pandas as pd


def find_managers(employee: pd.DataFrame) -> pd.DataFrame:
    cnt = employee.managerId.value_counts()
    return employee.loc[employee.id.isin(cnt[cnt >= 5].index), ["name"]]
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
