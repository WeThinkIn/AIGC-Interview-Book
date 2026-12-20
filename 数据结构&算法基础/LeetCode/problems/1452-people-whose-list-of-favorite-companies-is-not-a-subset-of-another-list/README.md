# 1452. 收藏清单

[力扣中国站原题](https://leetcode.cn/problems/people-whose-list-of-favorite-companies-is-not-a-subset-of-another-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

找出收藏清单不包含于任何其他人清单中的用户编号。

## 用公司到用户的位集求交

为每家公司建立收藏它的用户位集。对某用户的所有公司取位集交集，检查是否仅剩该用户。

## 为什么成立

一个人包含当前用户的整个清单，当且仅当他对清单上的每家公司都在对应位集中。交集除自身外没有成员时当前用户符合条件。

## Python 3 实现

```python
class Solution:
    def peopleIndexes(self, favoriteCompanies):
        groups = {}
        for i, row in enumerate(favoriteCompanies):
            for x in row:
                groups[x] = groups.get(x, 0) | 1 << i
        ans = []
        for i, row in enumerate(favoriteCompanies):
            common = groups[row[0]]
            for x in row[1:]:
                common &= groups[x]
                if common == 1 << i:
                    break
            if common == 1 << i:
                ans.append(i)
        return ans
```

时间为 O(L⌈n/w⌉)，L 为收藏总数，w 为机器字位数，辅助空间为 O(u⌈n/w⌉)，u 为公司数。

## 边界与验证

每个清单非空。按用户编号顺序遍历，结果自然升序。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
