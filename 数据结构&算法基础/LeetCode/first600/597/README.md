# 597. 好友申请 I：总体通过率

简单 · 数据库 · [原题](https://leetcode.cn/problems/friend-requests-i-overall-acceptance-rate/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../596/README.md) · [下一题](../598/README.md)

计算不同通过关系数相对不同申请关系数的比值，四舍五入保留两位小数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0597.Friend%20Requests%20I%20Overall%20Acceptance%20Rate/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 两表各自按有向用户对去重

在两张表中分别对发起方与接收方组成的有序对计数，最后相除。用空值保护分母并补零，Pandas 使用十进制舍入。

### 为什么成立

两种计数的范围各自独立，同一关系的多次记录只算一次。分别聚合能保留在申请表中找不到的通过关系。

时间复杂度为 `排序去重 O(n log n + m log m)，哈希去重期望 O(n+m)`，辅助空间为 `O(n+m)`。

### 边界条件

空申请表按零处理，日期不参与去重。由于两表独立，比值可能大于一。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH sent AS (
    SELECT COUNT(DISTINCT (sender_id, send_to_id)) AS n
    FROM FriendRequest
), accepted AS (
    SELECT COUNT(DISTINCT (requester_id, accepter_id)) AS n
    FROM RequestAccepted
)
SELECT COALESCE(ROUND(accepted.n::numeric / NULLIF(sent.n, 0), 2), 0) AS accept_rate
FROM sent CROSS JOIN accepted;
```

### Pandas

```python
import pandas as pd


def overall_acceptance(
    friend_request: pd.DataFrame, request_accepted: pd.DataFrame
) -> pd.DataFrame:
    from decimal import Decimal, ROUND_HALF_UP

    sent = len(friend_request.drop_duplicates(["sender_id", "send_to_id"]))
    accepted = len(request_accepted.drop_duplicates(["requester_id", "accepter_id"]))
    rate = (
        (Decimal(accepted) / sent).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if sent
        else 0
    )
    return pd.DataFrame({"accept_rate": [float(rate)]})
```

## 本地复核

PostgreSQL 通过 0 + 3 组、Pandas 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
