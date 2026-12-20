# 42. 接雨水

[中国站原题](https://leetcode.cn/problems/trapping-rain-water/) · 双指针 · 困难 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/trapping-rain-water/submissions/764027173/)已核对 326/326 个用例。运行时间 7 ms，击败 **86.81%**，内存 20.8 MB，击败 58.29%。 [查看同语言对比](../../官方判题.md)

计算一维柱状地形下雨后可以积存的总水量，每根柱子的宽度为一。

## 按两侧已知最高墙中较低的一侧结算

左右指针外侧是已经结算的柱子，分别维护两侧已知最高墙。若左侧高度更低，处理左指针，否则处理右指针。新柱子抬高本侧墙时贡献零。

## 为什么成立

处理左侧时，右侧已经存在不低于左墙的阻挡。新柱低于左墙时，水面由左墙决定。若新柱更高，它无法在自身上方积水。处理右侧同理。

## Python 3

```python
class Solution:
    def trap(self, height: list[int]) -> int:
        left, right = 0, len(height) - 1
        low = high = total = 0
        while left <= right:
            if low <= high:
                value = height[left]
                low = max(low, value)
                total += low - value
                left += 1
            else:
                value = height[right]
                high = max(high, value)
                total += high - value
                right -= 1
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

面积按每个位置的水深相加。只用左右相邻柱的高度会漏掉长凹槽中间的水。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 三数之和](../0015-3sum/README.md) · [下一题 · 无重复字符的最长子串](../0003-longest-substring-without-repeating-characters/README.md)
