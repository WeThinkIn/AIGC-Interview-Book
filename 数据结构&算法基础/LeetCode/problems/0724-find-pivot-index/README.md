# 724. 寻找数组的中心下标

[力扣中国站原题](https://leetcode.cn/problems/find-pivot-index/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/find-pivot-index/submissions/764155226/)已核对 747/747 个用例。运行时间 4 ms，击败 **80.96%**，内存 19.9 MB，击败 98.98%。 [查看同语言对比](../../官方判题.md)

找出左右元素之和相等的最左下标。

## 用总和消去右半边求和

先计算全数组的和。扫描到一个位置时，左侧已知，右侧就等于总和减左侧和再减当前元素。

## 为什么成立

两侧相等恰好等价于两倍左侧和加当前值等于总和。从左到右首次命中自然满足最左要求。

## Python 3 实现

```python
class Solution:
    def pivotIndex(self, nums):
        total = sum(nums)
        left = 0
        for i, x in enumerate(nums):
            if left + left + x == total:
                return i
            left += x
        return -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

先判断再把当前位置的值加到左侧和。首尾空区间的和为零。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
