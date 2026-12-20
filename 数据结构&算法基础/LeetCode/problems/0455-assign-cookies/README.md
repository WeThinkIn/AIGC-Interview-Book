# 455. 分发饼干

[力扣中国站原题](https://leetcode.cn/problems/assign-cookies/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/assign-cookies/submissions/764050350/)已核对 25/25 个用例。运行时间 14 ms，击败 **92.43%**，内存 21.7 MB，击败 71.07%。 [查看同语言对比](../../官方判题.md)

一块饼干只分给一个孩子，只有大小达到胃口值才满意，求最多能满足几人。

## 让最小可用饼干满足最小胃口

将胃口和饼干尺寸升序排列。每次考察最小的未分配饼干，若够满足当前最小胃口就配给他，否则舍去。

## 为什么成立

连最小胃口都无法满足的饼干没有用途。若能够满足，把它分给最小胃口者可以用交换保留其余匹配，并给较大胃口留下更大的饼干。

## Python 3 实现

```python
class Solution:
    def findContentChildren(self, g, s):
        g.sort()
        s.sort()
        i = 0
        for size in s:
            if size >= g[i]:
                i += 1
                if i == len(g):
                    break
        return i
```

时间为 O(m log m+n log n)，辅助空间为 O(m+n)，用于排序。

## 边界与验证

题设孩子数为正，饼干可能为空。满足最后一个孩子后应停止，避免数组越界。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
