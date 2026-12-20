# 595. 大的国家

简单 · 数据库 · [原题](https://leetcode.cn/problems/big-countries/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../594/README.md) · [下一题](../596/README.md)

返回面积达到三百万平方公里或人口达到两千五百万的国家及其人口和面积。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/big-countries/submissions/764165108/) | 7/7 | 295 ms | 68.10% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/big-countries/submissions/764165180/) | 7/7 | 350 ms | 6.16% | 77 MB | 5.93% |

</div>

## 按两项门槛的并集筛选

在同一行上分别检查两个下界，用逻辑或合并条件，只投影所需三列。

### 为什么成立

一行即使同时满足两个标准也只经过一次筛选，恰好对应两个集合的并集。

时间复杂度为 `O(n)`，辅助空间为 `SQL 逐行筛选 O(1)，Pandas 布尔数组 O(n)`。

### 边界条件

门槛本身也符合条件，两个比较都需要保留等号。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT name, population, area
FROM World
WHERE area >= 3000000 OR population >= 25000000;
```

### Pandas

```python
import pandas as pd


def big_countries(world: pd.DataFrame) -> pd.DataFrame:
    return world.loc[
        (world.area >= 3000000) | (world.population >= 25000000),
        ["name", "population", "area"],
    ]
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
