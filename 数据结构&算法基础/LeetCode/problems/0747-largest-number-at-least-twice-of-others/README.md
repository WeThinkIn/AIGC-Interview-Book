# 747. 至少是其他数字两倍的最大数

[力扣中国站原题](https://leetcode.cn/problems/largest-number-at-least-twice-of-others/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/largest-number-at-least-twice-of-others/submissions/764156485/)已核对 231/231 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 79.59%。 [查看同语言对比](../../官方判题.md)

若最大值至少是其他每项的两倍则返回其下标，否则返回负一。

## 单次遍历保留前两大值

同时跟踪最大值、它的位置和第二大的值。发现新的最大值时，旧最大值自然变为第二大。

## 为什么成立

其他所有值都不超过第二大值，只需检查最大值能否达到第二大值的两倍。若做不到，第二大值本身就构成反例。

## Python 3 实现

```python
class Solution:
    def dominantIndex(self, nums):
        top = next_best = -1
        idx = -1
        for i, x in enumerate(nums):
            if x > top:
                top, next_best, idx = x, top, i
            elif x > next_best:
                next_best = x
        return idx if top >= 2 * next_best else -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题设非负且最大值唯一。刚好两倍也符合条件。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
