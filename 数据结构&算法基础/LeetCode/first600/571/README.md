# 571. 给定数字的频率查询中位数

困难 · 数据库 · [原题](https://leetcode.cn/problems/find-median-given-frequency-of-numbers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../570/README.md) · [下一题](../572/README.md)

给定每个数字的出现次数，求展开后的中位数并保留一位小数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0571.Find%20Median%20Given%20Frequency%20of%20Numbers/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 累计频数定位中央区间

按数值递增累计频数，把每个数字对应到一段名次。保留与一个或两个中央名次相交的段，求其数值的平均值。

### 为什么成立

两个中央名次若在同一段，取这个数本身即为中位数。若跨越两段，两个数各占一个中央位置，直接平均即可。

时间复杂度为 `O(d log d)，d 为不同数字数`，辅助空间为 `O(d)`。

### 边界条件

不能把大频次展开为逐行明细。判断区间时左端开、右端闭，零频数不构成有效区间。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
WITH blocks AS (
    SELECT num, frequency,
           SUM(frequency) OVER (ORDER BY num) AS hi,
           SUM(frequency) OVER () AS total
    FROM Numbers
    WHERE frequency > 0
)
SELECT ROUND(AVG(num), 1) AS median
FROM blocks
WHERE hi >= (total + 1) / 2
  AND hi - frequency < (total + 2) / 2;
```

### Pandas

```python
import pandas as pd


def median_frequency(numbers: pd.DataFrame) -> pd.DataFrame:
    data = numbers.loc[numbers["frequency"] > 0].sort_values("num")
    hi = data["frequency"].cumsum()
    total = data["frequency"].sum()
    middle = data.loc[
        (hi >= (total + 1) // 2) & (hi - data["frequency"] < (total + 2) // 2), "num"
    ]
    return pd.DataFrame({"median": [round(middle.mean(), 1)]})
```

## 本地复核

PostgreSQL 通过 0 + 3 组、Pandas 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
