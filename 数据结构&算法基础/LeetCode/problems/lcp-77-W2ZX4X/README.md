# LCP 77. 符文储备

[力扣中国站原题](https://leetcode.cn/problems/W2ZX4X/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

选出尽量多的整数重新排列，让所有相邻元素的绝对差不超过一。

## 在排序结果中按大于一的间隔分段

对数值排序，若某两项的差超过一就从右项重新开始，记录最长连续段的长度。

## 为什么成立

若排序后出现大于一的空缺，任何同时取空缺两边数字的排列都需要跨过这个空缺，因此不合法。单个连续段全部按升序取出已经符合要求。

## Python 3 实现

```python
class Solution:
    def runeReserve(self, runes):
        runes.sort()
        start = best = 0
        for i, x in enumerate(runes):
            if i and x - runes[i - 1] > 1:
                start = i
            best = max(best, i - start + 1)
        return best
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 边界与验证

重复值可全部保留并应计入长度。排序会改变输入次序。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
