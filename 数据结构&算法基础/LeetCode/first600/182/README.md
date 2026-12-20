# 182. 查找重复的电子邮箱

简单 · 数据库 · [原题](https://leetcode.cn/problems/duplicate-emails/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../181/README.md) · [下一题](../183/README.md)

列出在人员表中出现至少两次的邮箱，每个只返回一次。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/duplicate-emails/submissions/764162820/) | 15/15 | 233 ms | 59.57% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/duplicate-emails/submissions/764162874/) | 15/15 | 284 ms | 57.76% | 75.1 MB | 23.60% |

</div>

## 把邮箱分组后筛选重复组

按邮箱分组，在聚合之后保留行数大于一的组。Pandas 标出第二次及以后的出现位置，再对这些值去重。

### 为什么成立

组的大小等于该邮箱的出现次数。每个满足条件的分组只产生一条结果。

时间复杂度为 `哈希分组期望 O(n)`，辅助空间为 `O(u)，u 为不同邮箱数，Pandas 标记另用 O(n)`。

### 边界条件

出现三次也只返回一次。题目保证邮箱非空且不含大写字母。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT email AS "Email"
FROM Person
GROUP BY email
HAVING COUNT(*) > 1;
```

### Pandas

```python
import pandas as pd


def duplicate_emails(person: pd.DataFrame) -> pd.DataFrame:
    emails = person["email"]
    return emails[emails.duplicated()].drop_duplicates().to_frame("Email")
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
