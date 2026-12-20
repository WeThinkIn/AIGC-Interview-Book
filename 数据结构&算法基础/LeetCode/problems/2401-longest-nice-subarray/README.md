# 2401. 最长优雅子数组

[力扣中国站原题](https://leetcode.cn/problems/longest-nice-subarray/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

求最长连续区间，使其中任意两个不同位置上的数按位与都为零。

## 用位掩码维护互不冲突的滑动窗口

窗口掩码保存已被占用的所有二进制位。加入新数前，只要它与掩码有冲突就从左侧移除元素并异或取消占位，再将新数按位或进去。

## 为什么成立

合法窗口内同一位至多被一个数占用，因此移除一个数时异或只会清除它自己的位。每次停在最早不冲突的左端，就找到了以当前右端结束的最长合法区间。

## Python 3 实现

```python
class Solution:
    def longestNiceSubarray(self, nums):
        used = left = best = 0
        for i, x in enumerate(nums):
            while used & x:
                used ^= nums[left]
                left += 1
            used |= x
            if i - left + 1 > best:
                best = i - left + 1
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单元素区间总是合法。右端和左端各移动至多 n 次，即使有内层循环仍是线性时间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
