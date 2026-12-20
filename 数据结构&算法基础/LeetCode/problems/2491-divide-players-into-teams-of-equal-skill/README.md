# 2491. 划分技能点相等的团队

[力扣中国站原题](https://leetcode.cn/problems/divide-players-into-teams-of-equal-skill/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

将所有选手两两组队，每队技能和必须相同，求每队技能乘积的总和，无解则返回负一。

## 用固定团队总分查询互补技能频数

用总技能除以队伍数得到唯一可能的共同分数，不能整除就无解。再逐种技能查对应互补值的频数，计入每名选手与所需搭档的乘积，最后除以二。

## 为什么成立

不同的互补技能必须一一匹配，频数相等就能全部配完。若某值等于自身互补，则其他组都占偶数人，总人数又为偶数，所以它也恰好成对。每队从两名成员各计一次，需除二。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def dividePlayers(self, skill):
        count = Counter(skill)
        total, extra = divmod(sum(skill), len(skill) // 2)
        if extra:
            return -1
        chem = 0
        for x, c in count.items():
            y = total - x
            if count[y] != c:
                return -1
            chem += c * x * y
        return chem // 2
```

时间为 O(n)，辅助空间为 O(d)，d 为不同技能值个数。

## 边界与验证

互补值不存在时频数为零。所有技能相同也可以正常配对。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
