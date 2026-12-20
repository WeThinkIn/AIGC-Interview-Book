# 177. 第N高的薪水

中等 · 数据库 · [原题](https://leetcode.cn/problems/nth-highest-salary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../176/README.md) · [下一题](../178/README.md)

查询第 N 高的不同工资，若名次不存在返回空值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/nth-highest-salary/submissions/764162271/) | 18/18 | 236 ms | 44.16% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/nth-highest-salary/submissions/764162333/) | 18/18 | 342 ms | 10.28% | 74.6 MB | 30.21% |

</div>

## 不同工资去重后定位指定名次

先删除重复工资，按降序跳过前 N 减一档，最多取一档。用标量子查询包装结果，使空结果转为单个空值。

### 为什么成立

去重后每个名次只占一行，偏移量与名次有固定的一位差。Pandas 使用升序后的倒数第 N 个元素完成同样的选择。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

非正名次返回空值，偏移不允许为负。函数通过表别名明确区分返回列和输入表字段。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
CREATE OR REPLACE FUNCTION NthHighestSalary(N INT)
RETURNS TABLE (Salary INT) AS $$
BEGIN
  RETURN QUERY
  SELECT (SELECT DISTINCT e.salary
          FROM Employee AS e
          WHERE N > 0 AND e.salary IS NOT NULL
          ORDER BY e.salary DESC
          LIMIT 1 OFFSET GREATEST(N - 1, 0));
END;
$$ LANGUAGE plpgsql;
```

### Pandas

```python
import pandas as pd


def nth_highest_salary(employee: pd.DataFrame, N: int) -> pd.DataFrame:
    values = employee["salary"].dropna().unique()
    values.sort()
    v = values[-N] if 1 <= N <= len(values) else None
    return pd.DataFrame({f"getNthHighestSalary({N})": [v]})
```

## 本地复核

PostgreSQL 通过 2 + 3 组、Pandas 通过 2 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
