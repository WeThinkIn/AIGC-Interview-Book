# 995. K 连续位的最小翻转次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-k-consecutive-bit-flips/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次翻转恰好 k 个连续位，求把整个二元数组变成一所需的最少次数。

## 在原数组标记翻转起点并维护奇偶性

从左向右维护仍覆盖当前位的翻转次数奇偶性，在每次翻转的起点加二作为标记。窗口滑走时按标记撤销其影响。

## 为什么成立

先前的位置一旦确定，能够改变当前位且不碰前缀的窗口只能从当前位置开始。当前有效值为零时必须翻转，为一时不必翻转。

## Python 3 实现

```python
class Solution:
    def minKBitFlips(self, nums, k):
        active = ans = 0
        for i, x in enumerate(nums):
            if i >= k and nums[i - k] >= 2:
                active ^= 1
                nums[i - k] -= 2
            if x == active:
                if i + k > len(nums):
                    return -1
                nums[i] += 2
                active ^= 1
                ans += 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

末尾不足 k 位仍需翻转则无解。本实现复用输入数组保存标记，结束后部分元素可能仍带标记。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 队列 · 数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
