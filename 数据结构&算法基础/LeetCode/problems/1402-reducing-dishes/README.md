# 1402. 做菜顺序

[力扣中国站原题](https://leetcode.cn/problems/reducing-dishes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

选择若干道菜并决定制作顺序，使满意度乘以完成时间的总和最大，允许一道不做。

## 逆序挑菜，判断放到最前面能否提高总分

按满意度降序考虑，每次把下一道放到已有序列的最前面。这会使已选菜全部晚一分钟完成，新增总分等于当前已选满意度之和。

## 为什么成立

固定数量时，选择满意度最高的一批并按升序制作最好。随着选择数量增加，边际收益是降序前缀和。一旦不再为正，以后加入的值只会更小，无需继续。

## Python 3 实现

```python
class Solution:
    def maxSatisfaction(self, satisfaction):
        running = ans = 0
        for value in sorted(satisfaction, reverse=True):
            running += value
            if running <= 0:
                break
            ans += running
        return ans
```

时间为 O(n log n)，辅助空间为 O(n) 排序空间。

## 边界与验证

负满意度也可能值得加入，因为它能推迟高满意度的菜。判断条件是整个前缀和。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
