# 196. 删除重复的电子邮箱

简单 · 数据库 · [原题](https://leetcode.cn/problems/delete-duplicate-emails/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../195/README.md) · [下一题](../197/README.md)

直接修改人员表，每个邮箱只保留编号最小的那一行。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | [官网通过](https://leetcode.cn/problems/delete-duplicate-emails/submissions/764163626/) | 22/22 | 306 ms | 48.78% | 0 B | 100.00% |
| [Pandas](pandas_answer.py) | [官网通过](https://leetcode.cn/problems/delete-duplicate-emails/submissions/764163710/) | 22/22 | 362 ms | 6.79% | 75.4 MB | 23.55% |

</div>

## 删除同邮箱中存在更小编号的记录

将表与自身按邮箱匹配，若存在编号更小的同邮箱行，就删除当前行。Pandas 先按编号排序再原地去重。

### 为什么成立

每个非最小编号都能找到更小编号作为见证，最小值找不到见证。因此最终恰好保留每组的一条最小编号记录。

时间复杂度为 `SQL 自连接最坏 O(n²)，Pandas 排序 O(n log n)`，辅助空间为 `O(n)，取决于连接与排序计划`。

### 边界条件

SQL 必须执行删除。Pandas 要原地修改，并且没有返回值。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
DELETE FROM Person AS p
USING Person AS earlier
WHERE earlier.email = p.email AND earlier.id < p.id;
```

### Pandas

```python
import pandas as pd


def delete_duplicate_emails(person: pd.DataFrame) -> None:
    person.sort_values("id", inplace=True)
    person.drop_duplicates("email", keep="first", inplace=True)
```

## 本地复核

PostgreSQL 通过 1 + 1 组、Pandas 通过 1 + 1 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
