# 2202. K 次操作后最大化顶端元素

[力扣中国站原题](https://leetcode.cn/problems/maximize-the-topmost-element-after-k-moves/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每步可弹出堆顶或放回一个曾弹出的元素，求恰好操作 k 次后能达到的最大堆顶。

## 区分连续弹出与最后一次放回

当 k 不超过长度时，比较连续弹出 k 次后露出的值和前 k−1 个元素中的最大值。超过长度且至少有两个元素时可直接取全局最大值。

## 为什么成立

若最终堆顶被放回过，它第一次被取出至多用了 k−1 步。若未被取出，除连续弹出的情况外，至少有一次放回及对应的再次弹出，故它也落入前 k−1 个。超过长度时可先清空，再用另一个元素反复放回、弹出，最后放回目标。

## Python 3 实现

```python
class Solution:
    def maximumTop(self, nums, k):
        n = len(nums)
        if k == 0:
            return nums[0]
        if n == 1:
            return -1 if k % 2 else nums[0]
        if k > n:
            return max(nums)
        best = nums[k] if k < n else -1
        for i in range(k - 1):
            if nums[i] > best:
                best = nums[i]
        return best
```

时间为 O(min(n,k+1))，辅助空间为 O(1)。

## 边界与验证

只有一个元素时只能交替弹出和放回。操作零次时直接保留堆顶，正好清空时不能访问越界位置。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
