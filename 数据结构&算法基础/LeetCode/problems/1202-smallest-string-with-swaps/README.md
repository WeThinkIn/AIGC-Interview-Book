# 1202. 交换字符串中的元素

[力扣中国站原题](https://leetcode.cn/problems/smallest-string-with-swaps/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

允许重复交换指定下标对的字符，求能得到的字典序最小字符串。

## 按可交换连通分量独立排序

通过并查集把可以相互传递字符的下标合并。每组字母倒序排列，再按原位置从左到右弹出所在组当前最小字母。

## 为什么成立

沿连通路径正向再反向交换可实现两端互换且恢复中间字符，因此同一分量可以任意重排。各组独立，越靠前的位置选越小越优。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def smallestStringWithSwaps(self, s, pairs):
        n = len(s)
        p = list(range(n))
        size = [1] * n

        def root(x):
            while p[x] != x:
                p[x] = p[p[x]]
                x = p[x]
            return x

        for x, y in pairs:
            x, y = root(x), root(y)
            if x == y:
                continue
            if size[x] < size[y]:
                x, y = y, x
            p[y] = x
            size[x] += size[y]
        groups = defaultdict(list)
        for i, c in enumerate(s):
            groups[root(i)].append(c)
        for a in groups.values():
            a.sort(reverse=True)
        return "".join(groups[root(i)].pop() for i in range(n))
```

时间为 O((n+m)α(n)+n log n)，辅助空间为 O(n)。

## 边界与验证

没有配对的下标单独成组，字符原样保留。重复给出同一对不会增加可用字符。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
