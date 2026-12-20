# 413. 等差数列划分

[力扣中国站原题](https://leetcode.cn/problems/arithmetic-slices/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/arithmetic-slices/submissions/764048474/)已核对 16/16 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 95.67%。 [查看同语言对比](../../官方判题.md)

统计长度至少为三的连续等差子数组数目。

## 累计以当前位置结束的等差段

相邻两段差值相等时，把以上一个元素结束的所有等差段向右延长，并新添一个长度为三的段。否则将当前段数清零。

## 为什么成立

每个合法子数组唯一对应一个右端点。能结束于此处的长段去掉最后一项后仍是合法段，另加唯一的三项段，递推完整。

## Python 3 实现

```python
class Solution:
    def numberOfArithmeticSlices(self, nums):
        ans = tail = 0
        for i in range(2, len(nums)):
            if nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2]:
                tail += 1
                ans += tail
            else:
                tail = 0
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只统计连续片段。公差为零或负数也满足条件。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
