# 1991. 找到数组的中间位置

[力扣中国站原题](https://leetcode.cn/problems/find-the-middle-index-in-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

找出左右两侧元素和相等的最左下标。

## 用总和与左侧累计和定位首个平衡点

先求总和，再从左向右扫描。在累加当前值之前，检查左侧和的两倍加上当前值是否等于总和。

## 为什么成立

右侧和等于总和减去左侧和与当前值，等式移项即可得到检查条件。按下标递增首次满足时必是最左的答案。

## Python 3 实现

```python
class Solution:
    def findMiddleIndex(self, nums):
        total = sum(nums)
        left = 0
        for i, x in enumerate(nums):
            if 2 * left + x == total:
                return i
            left += x
        return -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空侧和为零。数组中可有负数，无解时返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
