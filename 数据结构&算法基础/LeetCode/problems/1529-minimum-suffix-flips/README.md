# 1529. 最少的后缀翻转次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-suffix-flips/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

从全零串出发，每次翻转某个位置开始的整个后缀，求得到目标串的最少操作数。

## 统计相邻位之间必须发生的翻转

在目标串最前面补一个虚拟零，统计从前到后相邻字符不同的次数。

## 为什么成立

一次后缀翻转只改变该后缀左边界两侧的异同关系，其内部相邻位同时变化而关系不变。因此每个不同边界至少操作一次，依次操作正好得到目标。

## Python 3 实现

```python
class Solution:
    def minFlips(self, target):
        last = "0"
        ans = 0
        for x in target:
            if x != last:
                ans += 1
            last = x
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首位为一时需要从开头翻转。首段为零时不需要额外动作。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
