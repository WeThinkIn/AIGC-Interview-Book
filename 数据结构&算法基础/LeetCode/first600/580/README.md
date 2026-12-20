# 580. 统计各专业学生人数

中等 · 数据库 · [原题](https://leetcode.cn/problems/count-student-number-in-departments/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../579/README.md) · [下一题](../581/README.md)

列出所有院系及学生人数，按人数降序、名称升序排列。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0580.Count%20Student%20Number%20in%20Departments/README.md)（CC BY-SA 4.0）核对题意和接口。数据库表结构与练习函数名按公开资料和本地测试约定编写。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [PostgreSQL](solution.sql) | 会员题 · 仅本地 | — | — | — | — | — |
| [Pandas](pandas_answer.py) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 以院系为主表统计学生数

从院系表左连接学生表，按院系编号和名称分组，对学生编号计数。Pandas 把每组人数映射回完整院系表并补零。

### 为什么成立

左连接保留所有院系，没有学生时匹配列为空。COUNT 对空编号不计数，因此能得到准确的零。

时间复杂度为 `常见哈希连接下 O(s+d log(d+1))，s 名学生、d 个院系`，辅助空间为 `O(s+d)`。

### 边界条件

不要对左连接结果使用 COUNT(*)。同名院系也需按不同编号分别统计。

复杂度按常见执行计划估计。索引、数据分布和数据库选择的连接方式都会影响实际代价。

### PostgreSQL

```sql
SELECT d.dept_name, COUNT(s.student_id) AS student_number
FROM Department d
LEFT JOIN Student s ON s.dept_id = d.dept_id
GROUP BY d.dept_id, d.dept_name
ORDER BY student_number DESC, d.dept_name;
```

### Pandas

```python
import pandas as pd


def department_sizes(student: pd.DataFrame, department: pd.DataFrame) -> pd.DataFrame:
    out = department[["dept_name"]].copy()
    out["student_number"] = (
        department["dept_id"]
        .map(student["dept_id"].value_counts())
        .fillna(0)
        .astype(int)
    )
    return out.sort_values(["student_number", "dept_name"], ascending=[False, True])
```

## 本地复核

PostgreSQL 通过 0 + 2 组、Pandas 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
