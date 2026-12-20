# 596. 至少 5 名学生的课

简单 · 数据库 · [原题](https://leetcode.cn/problems/classes-with-at-least-5-students/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../595/README.md) · [下一题](../597/README.md)

找出报名人数至少为五的课程。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/classes-with-at-least-5-students/submissions/764165242/) | 11/11 | 634 ms | 5.56% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/classes-with-at-least-5-students/submissions/764165334/) | 11/11 | 345 ms | 5.68% | 75.1 MB | 24.35% |

</div>

## 按课程分组统计报名人数

按课程名称分组并统计行数，保留计数达到五的组。

### 为什么成立

学生与课程组成主键，同一学生对同一课程只有一条记录，组内行数就等于该课程的不同学生数。

时间复杂度为 `哈希分组期望 O(n)`，辅助空间为 `O(u)，u 为不同课程数`。

### 边界条件

若换成允许重复报名记录的表，需要先按学生与课程去重。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT class
FROM Courses
GROUP BY class
HAVING COUNT(*) >= 5;
```

### Pandas

```python
import pandas as pd


def find_classes(courses: pd.DataFrame) -> pd.DataFrame:
    cnt = courses["class"].value_counts(sort=False)
    return pd.DataFrame({"class": cnt[cnt >= 5].index})
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
