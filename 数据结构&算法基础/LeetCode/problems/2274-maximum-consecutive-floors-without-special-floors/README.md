# 2274. 不含特殊楼层的最大连续楼层数

[力扣中国站原题](https://leetcode.cn/problems/maximum-consecutive-floors-without-special-floors/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

在给定闭区间内排除所有特殊楼层，求最长一段连续普通楼层的数量。

## 排序后比较相邻特殊楼层的间隙

把特殊楼层排序，从下界前一层作为虚拟边界开始扫描。每遇到一个特殊楼层就比较它和前一个边界之间的普通楼层数，最后补上顶部一段。

## 为什么成立

任意一段连续普通楼层都包含于两个相邻特殊楼层或区间边界形成的间隙内。取各个完整间隙的最大长度即可。

## Python 3 实现

```python
class Solution:
    def maxConsecutive(self, bottom, top, special):
        special.sort()
        prev = bottom - 1
        best = 0
        for x in special:
            best = max(best, x - prev - 1)
            prev = x
        return max(best, top - prev)
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

首尾都可能是特殊楼层，相邻特殊层之间的长度为零，全部特殊时答案也是零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
