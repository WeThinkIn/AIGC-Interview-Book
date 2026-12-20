# 84. 柱状图中最大的矩形

[中国站原题](https://leetcode.cn/problems/largest-rectangle-in-histogram/) · 栈 · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764031503/)已核对 99/99 个用例。运行时间 68 ms，击败 **99.98%**，内存 29.7 MB，击败 97.29%。 [查看同语言对比](../../官方判题.md)

在连续柱形图中选择一段相邻柱子，求能放入的最大矩形面积。

## 弹栈时计算以当前柱高为下界的宽度

保持严格递增的柱高下标栈，以 −1 作为左哨兵。遇到不高于栈顶的柱子，就弹出并计算从新栈顶后一位到当前下标前一位的矩形。最后额外扫描一个高度零。

## 为什么成立

弹出时区间内每根柱都至少有被弹出的高度。若当前高度更低，右边界已确定。若相等，则由较新的同高柱继承更远的左边界，后面仍可算出同一高度的最大宽度。

## Python 3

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

## 对照实现 · 同高柱只保留最早的可用起点

栈中保存矩形最早起点和高度。遇到更矮的柱子时，弹出较高候选并计算它们能达到的面积，当前高度可以继承最早的起点。高度相同则沿用已有记录。

候选从入栈到出栈经过的柱子都不低于该高度。第一个更低的柱子确定右边界，未弹出的候选统一延伸到数组末尾。

时间为 O(n)，辅助空间为 O(n)。相同高度再次出现时，最早起点总能提供至少一样宽的矩形。栈中存的是二元组，单个候选比只存下标更耗内存。

```python
class Solution:
    def largestRectangleArea(self, heights):
        best = 0
        stack = [(-1, 0)]
        for i, x in enumerate(heights):
            start = i
            while stack[-1][1] > x:
                start, h = stack.pop()
                area = h * (i - start)
                if area > best:
                    best = area
            if stack[-1][1] < x:
                stack.append((start, x))
        end = len(heights)
        for start, h in stack:
            area = h * (end - start)
            if area > best:
                best = area
        return best
```

## 边界与验证

宽度是 i−stack[-1]−1。末尾的虚拟零用于处理单调递增的输入，不能在下轮把它当成真实数组下标访问。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 每日温度](../0739-daily-temperatures/README.md) · [下一题 · 数组中的第K个最大元素](../0215-kth-largest-element-in-an-array/README.md)
