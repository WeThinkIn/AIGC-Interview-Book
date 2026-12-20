# 768. 最多能完成排序的块 II

[力扣中国站原题](https://leetcode.cn/problems/max-chunks-to-make-sorted-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

将允许重复的数组切成最多块，分别排序后拼成完整升序数组。

## 单调栈合并被新值跨过的分块

每一块只保留最大值。读到新值比最后一块的最大值小时，依次吞并所有最大值超过它的块，并保留其中最大的值。

## 为什么成立

一条分界线若左侧存在比右侧更大的数，就不可能保留。新元素只破坏末尾若干分界线，合并时恰好去掉所有被破坏的边界，因此剩余的每一条都可安全保留。

## Python 3 实现

```python
class Solution:
    def maxChunksToSorted(self, arr):
        stack = []
        for x in arr:
            if stack and stack[-1] > x:
                peak = stack.pop()
                while stack and stack[-1] > x:
                    stack.pop()
                stack.append(peak)
            else:
                stack.append(x)
        return len(stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等的值可以分在不同块中，弹栈条件要用严格大于。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
