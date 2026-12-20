# 11. 盛最多水的容器

[中国站原题](https://leetcode.cn/problems/container-with-most-water/) · 双指针 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/container-with-most-water/submissions/764027101/)已核对 65/65 个用例。运行时间 22 ms，击败 **98.66%**，内存 29 MB，击败 83.39%。 [查看同语言对比](../../官方判题.md)

两根竖线与横轴围成容器，求所有下标对中能盛水的最大面积。

## 跳过所有无法抬高短边的位置

从最宽的一对开始，面积等于宽度乘以短边高度。记下当前短边，向内跳过两侧所有高度不超过它的线。

## 为什么成立

余下候选的宽度严格减小。若再使用高度不超过旧短边的端点，面积必然无法超过刚计算的值，因此跳过这些端点不会损失更优解。

## Python 3

```python
class Solution:
    def maxArea(self, height: list[int]) -> int:
        left, right = 0, len(height) - 1
        best = 0
        while left < right:
            short = min(height[left], height[right])
            best = max(best, short * (right - left))
            # 宽度只会缩小，高度不超过旧短边的候选都可以跳过。
            while left < right and height[left] <= short:
                left += 1
            while left < right and height[right] <= short:
                right -= 1
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

等高端点也可以跳过。只移动较高一侧可能错过更大的组合，例如 [1,8,6,2,5,4,8,3,7]。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 移动零](../0283-move-zeroes/README.md) · [下一题 · 三数之和](../0015-3sum/README.md)
