# 585. 2016年的投资

中等 · 数据库 · [原题](https://leetcode.cn/problems/investments-in-2016/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../584/README.md) · [下一题](../586/README.md)

对上一年保额有重复且城市坐标独一无二的投保人，合计本年保额。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/investments-in-2016/submissions/764164846/) | 24/24 | 438 ms | 8.06% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/investments-in-2016/submissions/764164909/) | 24/24 | 321 ms | 73.65% | 75.4 MB | 27.02% |

</div>

## 独立统计同保额和同坐标的记录数

在同一份完整数据上分别计数，第一组按上一年保额，第二组按纬度和经度。保额计数大于一且坐标计数等于一时纳入总和。

### 为什么成立

两个条件都依赖全表，先筛选再计算另一个频次可能误判。独立加标记后取交集可以保留准确的合格行。

时间复杂度为 `SQL 窗口排序 O(n log n)，Pandas 哈希标记期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

地点由两个坐标共同确定。求和后再四舍五入，避免逐行舍入。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH marked AS (
    SELECT tiv_2016, COUNT(*) OVER (PARTITION BY tiv_2015) AS same_amount,
           COUNT(*) OVER (PARTITION BY lat, lon) AS same_place
    FROM Insurance
)
SELECT ROUND(SUM(tiv_2016::numeric), 2) AS tiv_2016
FROM marked
WHERE same_amount > 1 AND same_place = 1;
```

### Pandas

```python
import pandas as pd


def find_investments(insurance: pd.DataFrame) -> pd.DataFrame:
    from decimal import Decimal, ROUND_HALF_UP

    ok = insurance.duplicated("tiv_2015", keep=False) & ~insurance.duplicated(
        ["lat", "lon"], keep=False
    )
    v = insurance.loc[ok, "tiv_2016"]
    value = (
        sum((Decimal(str(x)) for x in v), Decimal("0")).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        if len(v)
        else None
    )
    return pd.DataFrame({"tiv_2016": [float(value) if value is not None else None]})
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
