# 180. 连续出现的数字

中等 · 数据库 · [原题](https://leetcode.cn/problems/consecutive-numbers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../179/README.md) · [下一题](../181/README.md)

找出按日志编号排列后连续出现至少三次的数字。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/consecutive-numbers/submissions/764162525/) | 23/23 | 264 ms | 52.59% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/consecutive-numbers/submissions/764162592/) | 23/23 | 388 ms | 14.67% | 75.7 MB | 11.00% |

</div>

## 检查每个数字前后相邻的记录

将每条记录作为连续三项的中间项，比较其上一条和下一条的数字。最后对符合条件的值去重。

### 为什么成立

长度至少为三的连续段必然存在一个内部元素，反过来前后都相同的中间项就能证明存在这样的段。

时间复杂度为 `O(n log n)，有序输入可线性扫描`，辅助空间为 `O(n)`。

### 边界条件

输入的物理行序可能被打乱，先按编号确定顺序。更长的连续段只输出一次。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT DISTINCT num AS "ConsecutiveNums"
FROM (
    SELECT num, LAG(num) OVER w AS before, LEAD(num) OVER w AS after
    FROM Logs
    WINDOW w AS (ORDER BY id)
) AS t
WHERE num = before AND num = after;
```

### Pandas

```python
import pandas as pd


def consecutive_numbers(logs: pd.DataFrame) -> pd.DataFrame:
    s = logs.sort_values("id")["num"]
    v = s[(s == s.shift(1)) & (s == s.shift(-1))]
    return v.drop_duplicates().to_frame("ConsecutiveNums")
```

## 本地复核

PostgreSQL 通过 1 + 2 组、Pandas 通过 1 + 2 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
