# 2104. 子数组范围和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-subarray-ranges/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

求所有非空连续子数组的最大值与最小值之差的总和。

## 用单调栈分别统计最大值与最小值贡献

分别执行一次求最大和最小贡献的单调栈扫描。元素弹出时，前一个栈顶与当前位置分别确定它担当极值时左右端点的可选范围。

## 为什么成立

以最大值为例，左侧停在严格更大的位置，右侧停在首个大于等于它的位置。每个子数组只归给最右侧最大值，两侧可选数相乘即为贡献次数。最小值同理。

## Python 3 实现

```python
class Solution:
    def subArrayRanges(self, nums):
        def contribution(high):
            stack = [-1]
            res = 0
            for i in range(len(nums) + 1):
                while len(stack) > 1 and (
                    i == len(nums)
                    or (
                        nums[stack[-1]] <= nums[i]
                        if high
                        else nums[stack[-1]] >= nums[i]
                    )
                ):
                    j = stack.pop()
                    res += nums[j] * (j - stack[-1]) * (i - j)
                stack.append(i)
            return res

        return contribution(True) - contribution(False)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等元素的边界一边严格一边非严格，避免重复计算。末尾额外一轮清空所有候选。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
