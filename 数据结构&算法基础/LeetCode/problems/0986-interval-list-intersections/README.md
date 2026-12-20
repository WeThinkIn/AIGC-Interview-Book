# 986. 区间列表的交集

[力扣中国站原题](https://leetcode.cn/problems/interval-list-intersections/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

给定两组各自有序且内部不相交的闭区间，返回两组区间的全部交集。

## 按较早结束的区间推进双指针

比较当前两段，取较大左端点和较小右端点。记录合法交集后，移动右端点较小的区间，端点相等时同时移动。

## 为什么成立

较早结束的当前段不可能再与对方后续区间相交，因此推进它不会漏解。每次至少有一侧前进，结果按顺序产生。

## Python 3 实现

```python
class Solution:
    def intervalIntersection(self, firstList, secondList):
        i = j = 0
        out = []
        while i < len(firstList) and j < len(secondList):
            a, b = firstList[i]
            c, d = secondList[j]
            lo = max(a, c)
            hi = min(b, d)
            if lo <= hi:
                out.append([lo, hi])
            if b <= d:
                i += 1
            if d <= b:
                j += 1
        return out
```

时间为 O(m+n)，辅助空间为 O(1)，不含输出。

## 边界与验证

闭区间相切仍有一个公共点。任一列表为空时返回空列表。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 扫描线

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
