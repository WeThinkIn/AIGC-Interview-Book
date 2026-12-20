# 197. 上升的温度

简单 · 数据库 · [原题](https://leetcode.cn/problems/rising-temperature/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../196/README.md) · [下一题](../198/README.md)

返回比前一自然日温度更高的记录编号。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/rising-temperature/submissions/764163791/) | 15/15 | 237 ms | 65.06% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/rising-temperature/submissions/764163881/) | 15/15 | 303 ms | 57.63% | 75.9 MB | 29.77% |

</div>

## 用自然日减一匹配昨天的观测值

按日期匹配同一张表，以今天减一天定位昨天，再筛选严格升温的行。

### 为什么成立

题目保证每天最多一个记录，因此匹配成功时比较的一定是相邻两个自然日的温度。

时间复杂度为 `哈希连接期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

日期可能缺失，不能直接用上一条记录代替昨天。跨月和闰日由日期运算处理。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT t.id
FROM Weather AS t
JOIN Weather AS y ON y.recordDate = t.recordDate - 1
WHERE t.temperature > y.temperature;
```

### Pandas

```python
import pandas as pd


def rising_temperature(weather: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(weather["recordDate"])
    temp = pd.Series(weather.temperature.to_numpy(), index=dates)
    prev = (dates - pd.Timedelta(days=1)).map(temp)
    return weather.loc[weather.temperature > prev, ["id"]]
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
