# 262. 行程和用户

困难 · 数据库 · [原题](https://leetcode.cn/problems/trips-and-users/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../261/README.md) · [下一题](../263/README.md)

计算指定三天中乘客和司机都未被禁止的订单取消率，只列有合格订单的日期。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/trips-and-users/submissions/764163959/) | 12/12 | 291 ms | 34.09% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/trips-and-users/submissions/764164031/) | 12/12 | 355 ms | 42.36% | 75.9 MB | 20.84% |

</div>

## 先筛双方资格，再对每天的取消标志求均值

分别检查乘客和司机的用户状态，把两个方向的取消都记作一，正常完成记零，随后按日期求平均。

### 为什么成立

同一组内一的个数就是合格取消单数，总行数就是合格订单数，平均值恰好是所求比例。

时间复杂度为 `哈希连接及分组期望 O(n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

日期区间包含两端。Pandas 先用非负整数计算四舍五入到百分位的结果，避免二进制浮点临界值偏差。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT t.request_at AS "Day",
       ROUND(AVG((t.status <> 'completed')::integer), 2) AS "Cancellation Rate"
FROM Trips AS t
JOIN Users AS c ON c.users_id = t.client_id AND c.banned = 'No'
JOIN Users AS d ON d.users_id = t.driver_id AND d.banned = 'No'
WHERE t.request_at BETWEEN '2013-10-01' AND '2013-10-03'
GROUP BY t.request_at;
```

### Pandas

```python
import pandas as pd


def trips_and_users(trips: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    allowed = users.loc[users.banned == "No", "users_id"]
    day = trips["request_at"]
    valid = (
        trips.client_id.isin(allowed)
        & trips.driver_id.isin(allowed)
        & day.between("2013-10-01", "2013-10-03")
    )
    t = trips[valid]
    g = t["status"].ne("completed").groupby(t["request_at"])
    s, c = g.sum(), g.size()
    rate = ((200 * s + c) // (2 * c)) / 100
    return rate.rename("Cancellation Rate").rename_axis("Day").reset_index()
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
