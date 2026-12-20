# 586. 订单最多的客户

简单 · 数据库 · [原题](https://leetcode.cn/problems/customer-placing-the-largest-number-of-orders/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../585/README.md) · [下一题](../587/README.md)

返回下单数量最多的客户编号。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/customer-placing-the-largest-number-of-orders/submissions/764164982/) | 19/19 | 419 ms | 13.79% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/customer-placing-the-largest-number-of-orders/submissions/764165049/) | 19/19 | 291 ms | 60.24% | 74.9 MB | 26.90% |

</div>

## 先统计客户订单总数，再选择最大者

按客户汇总订单条数，再从各个分组中选出订单总数最大的客户。

### 为什么成立

订单编号唯一，每条记录恰好属于一个客户，因此组的大小就是实际下单数。

时间复杂度为 `哈希聚合与取最大值期望 O(n)`，辅助空间为 `O(u)，u 为客户数`。

### 边界条件

题目保证最多者唯一。若允许并列，可将计数等于最大值的所有行一起取出。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT customer_number
FROM orders
GROUP BY customer_number
ORDER BY COUNT(*) DESC
LIMIT 1;
```

### Pandas

```python
import pandas as pd


def largest_orders(orders: pd.DataFrame) -> pd.DataFrame:
    c = orders.customer_number.value_counts(sort=False)
    return pd.DataFrame({"customer_number": [c.idxmax()]})
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
