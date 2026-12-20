# 183. 从不订购的客户

简单 · 数据库 · [原题](https://leetcode.cn/problems/customers-who-never-order/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../182/README.md) · [下一题](../184/README.md)

找出从未下过订单的客户。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/customers-who-never-order/submissions/764162935/) | 12/12 | 233 ms | 47.92% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/customers-who-never-order/submissions/764163003/) | 12/12 | 306 ms | 29.23% | 74.9 MB | 27.85% |

</div>

## 按客户编号做反连接

逐个客户判断订单表内是否存在同一客户编号，只保留没有匹配项的人。

### 为什么成立

是否有过订单只取决于匹配记录是否存在。反连接不受同一客户重复下单或其他订单缺失客户编号的影响。

时间复杂度为 `哈希反连接期望 O(n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

不使用姓名匹配，重名客户仍各自判断。空订单表时返回全部客户。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT c.name AS "Customers"
FROM Customers AS c
WHERE NOT EXISTS (
    SELECT 1 FROM Orders AS o WHERE o.customerId = c.id
);
```

### Pandas

```python
import pandas as pd


def find_customers(customers: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    unused = ~customers["id"].isin(orders["customerId"])
    return customers.loc[unused, "name"].to_frame("Customers")
```

## 本地复核

PostgreSQL 通过 1 + 2 组、Pandas 通过 1 + 2 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
