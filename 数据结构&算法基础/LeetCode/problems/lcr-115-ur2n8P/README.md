# LCR 115. 序列重建

[力扣中国站原题](https://leetcode.cn/problems/ur2n8P/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断给定排列是否是所有子序列共同确定的唯一最短超序列。

## 检查每对相邻元素的顺序是否都被强制确定

把元素转换为目标排列中的位置。验证各序列下标严格递增，记录出现过的数字，以及每个相邻位置对是否曾共同出现。

## 为什么成立

全部数字都出现时，最短超序列必须含每个数字恰好一次。如果一对相邻元素没有被约束，交换它们仍然合法。反过来，所有相邻次序均被确定时只能是原排列。

## Python 3 实现

```python
class Solution:
    def sequenceReconstruction(self, nums, sequences):
        n = len(nums)
        position = [0] * (n + 1)
        for i, x in enumerate(nums):
            position[x] = i
        forced = bytearray(n)
        seen = bytearray(n)
        for seq in sequences:
            last = -2
            for x in seq:
                i = position[x]
                if i <= last:
                    return False
                seen[i] = 1
                if last + 1 == i:
                    forced[i] = 1
                last = i
        return all(seen) and all(forced[1:])
```

时间为 O(n+S)，辅助空间为 O(n)。

## 边界与验证

只有一个元素时也需确认它确实出现。S 为各子序列总长度。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
