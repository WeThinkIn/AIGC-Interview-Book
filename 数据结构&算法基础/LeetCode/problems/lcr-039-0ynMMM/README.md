# LCR 039. 柱状图中最大的矩形

[力扣中国站原题](https://leetcode.cn/problems/0ynMMM/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在连续柱形图中选择一段相邻柱子，求能放入的最大矩形面积。

## 弹栈时计算以当前柱高为下界的宽度

保持严格递增的柱高下标栈，以 −1 作为左哨兵。遇到不高于栈顶的柱子，就弹出并计算从新栈顶后一位到当前下标前一位的矩形。最后额外扫描一个高度零。

## 为什么成立

弹出时区间内每根柱都至少有被弹出的高度。若当前高度更低，右边界已确定。若相等，则由较新的同高柱继承更远的左边界，后面仍可算出同一高度的最大宽度。

## Python 3 实现

```python
class Solution:
    def largestRectangleArea(self, heights):
        stack = [-1]
        best = 0
        for i in range(len(heights) + 1):
            h = heights[i] if i < len(heights) else 0
            while stack[-1] >= 0 and heights[stack[-1]] >= h:
                bar = stack.pop()
                best = max(best, heights[bar] * (i - stack[-1] - 1))
            stack.append(i)
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

宽度是 i−stack[-1]−1。末尾的虚拟零用于处理单调递增的输入，不能在下轮把它当成真实数组下标访问。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
