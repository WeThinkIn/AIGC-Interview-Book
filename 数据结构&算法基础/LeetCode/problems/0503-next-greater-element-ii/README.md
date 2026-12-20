# 503. 下一个更大元素 II

[力扣中国站原题](https://leetcode.cn/problems/next-greater-element-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/next-greater-element-ii/submissions/764052750/)已核对 223/223 个用例。运行时间 15 ms，击败 **95.57%**，内存 20.9 MB，击败 68.58%。 [查看同语言对比](../../官方判题.md)

在环形数组里找每一项右侧最先遇到的更大值。

## 只在首轮入栈的循环单调栈

第一轮把未找到答案的下标按值不增压栈。第二轮只从数组开头补充候选值，不再加入新下标。

## 为什么成立

若 x 严格大于栈内某项，它上方的元素也都小于 x，因此可以连续弹出。这些位置在此前从未遇到更大值，第一次弹出即得到最近答案。

## Python 3 实现

```python
class Solution:
    def nextGreaterElements(self, nums):
        n = len(nums)
        out = [-1] * n
        stack = []
        for i, x in enumerate(nums):
            while stack and nums[stack[-1]] < x:
                out[stack.pop()] = x
            stack.append(i)
        for x in nums:
            while stack and nums[stack[-1]] < x:
                out[stack.pop()] = x
            if not stack:
                break
        return out
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等时不能出栈。扫完整圈仍在栈中的位置没有更大的值。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
