# 2163. 删除元素后和的最小差值

[力扣中国站原题](https://leetcode.cn/problems/minimum-difference-in-sums-after-removal-of-elements/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

长为 3n 的数组删除 n 个元素，余下元素按原序平分，求前半和减后半和的最小值。

## 枚举分界并用两个堆维护两侧极值和

正向扫描用大根堆保存各前缀最小的 n 个数及其和，反向用小根堆保存各后缀最大的 n 个数。在每个合法分界处比较两侧之差。

## 为什么成立

任何删除方案都能在保留的第 n 个和第 n+1 个元素之间画出分界。固定分界后两侧选择互不影响，左边越小、右边越大越好。堆只在新元素能改善边界时替换，始终保留最好的 n 个。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def minimumDifference(self, nums):
        n = len(nums) // 3
        small = [-x for x in nums[:n]]
        heapify(small)
        total = -sum(small)
        left = [total]
        for i in range(n, 2 * n):
            x = nums[i]
            if x < -small[0]:
                total += x + heapreplace(small, -x)
            left.append(total)
        large = nums[2 * n :]
        heapify(large)
        total = sum(large)
        best = left[n] - total
        for i in range(2 * n - 1, n - 1, -1):
            x = nums[i]
            if x > large[0]:
                total += x - heapreplace(large, x)
            best = min(best, left[i - n] - total)
        return best
```

时间为 O(n log(n+1))，辅助空间为 O(n)。

## 边界与验证

前缀长度从 n 到 2n，两个端点都要计算。题目求有符号差，允许负数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
