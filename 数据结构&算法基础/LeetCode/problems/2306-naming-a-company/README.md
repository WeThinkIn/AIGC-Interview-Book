# 2306. 公司命名

[力扣中国站原题](https://leetcode.cn/problems/naming-a-company/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

选择两个不同名字交换首字母，要求交换后两个新词都未出现过，求有效有序命名的数量。

## 首字母分组后去掉双方共有的后缀

按首字母把名字的剩余部分存入集合。枚举两组，分别剔除共有后缀，再把两侧的剩余数量相乘，最后乘二计入两种顺序。

## 为什么成立

一个后缀换到另一组后会与已有名字重复，当且仅当它本来就在另一组。去掉交集后两侧可以任意配对，交换首字母又是可逆的，因此不会重复统计不同的有序选择。

## Python 3 实现

```python
from collections import defaultdict
from itertools import combinations


class Solution:
    def distinctNames(self, ideas):
        groups = defaultdict(set)
        for word in ideas:
            groups[word[0]].add(word[1:])
        total = 0
        for a, b in combinations(groups.values(), 2):
            shared = len(a & b)
            total += (len(a) - shared) * (len(b) - shared)
        return total * 2
```

时间为 O(L + Σn)，L 为字符串总长，Σ 为首字母种数，辅助空间为 O(L)。

## 边界与验证

首字母相同的两个名字交换后不变，不必考虑。一个字母的名字对应空后缀。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
