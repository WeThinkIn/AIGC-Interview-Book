# 1944. 队列中可以看到的人数

[力扣中国站原题](https://leetcode.cn/problems/number-of-visible-people-in-a-queue/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给定互不相同的身高，求队伍中每个人能看到的右侧人数。

## 从右往左维护未被近处高个挡住的人

逆序处理，把比当前人矮的栈顶依次弹出并计数。若还有人留在栈中，当前人还能看到首个更高者，然后自己入栈。

## 为什么成立

栈顶到栈底按从近到远逐渐变高，每个弹出的较矮者都高过他前面的遮挡者。第一个更高者也可见，但会挡住更远的人。被弹出者以后又会被当前人挡住。

## Python 3 实现

```python
class Solution:
    def canSeePersonsCount(self, heights):
        stack = []
        out = [0] * len(heights)
        for i in range(len(heights) - 1, -1, -1):
            x = heights[i]
            count = 0
            while stack and stack[-1] < x:
                stack.pop()
                count += 1
            out[i] = count + bool(stack)
            stack.append(x)
        return out
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

队尾右侧无人。每个人只入栈和出栈各至多一次。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
