# 962. 最大宽度坡

[力扣中国站原题](https://leetcode.cn/problems/maximum-width-ramp/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

找出满足左值不大于右值的两个下标，使下标差最大。

## 记录前缀新低点并从右往左匹配

只保留严格刷新最小值的左端候选，再从最右端扫描。若右值足够大，就结算栈顶左端点并将其弹出。

## 为什么成立

未刷新最小值的左端总能被更靠左且更小或相等的元素替代。反向扫描第一次匹配时，当前右端已经是该候选能到达的最远位置。

## Python 3 实现

```python
class Solution:
    def maxWidthRamp(self, nums):
        stack = []
        for i, x in enumerate(nums):
            if not stack or x < nums[stack[-1]]:
                stack.append(i)
        ans = 0
        for j in range(len(nums) - 1, -1, -1):
            while stack and nums[stack[-1]] <= nums[j]:
                ans = max(ans, j - stack.pop())
            if not stack:
                break
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相同值也能配对。完全递减时最多与自己匹配，答案保持零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 双指针 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
