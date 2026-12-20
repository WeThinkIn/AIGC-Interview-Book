# 475. 供暖器

[力扣中国站原题](https://leetcode.cn/problems/heaters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/heaters/submissions/764051413/)已核对 30/30 个用例。运行时间 28 ms，击败 **76.73%**，内存 22.1 MB，击败 75.64%。 [查看同语言对比](../../官方判题.md)

所有供暖点半径相同，求能覆盖每栋房屋的最小半径。

## 取各房屋到最近供暖点距离的最大值

先排序供暖点。对每栋房屋二分查找第一个不在其左侧的点，与前一个点比较距离，求出该房屋的最低半径要求。

## 为什么成立

同一侧的点越远越不可能是最近点。所有房屋要求的最大值既是统一半径的下界，也足以让每栋房屋被自己的最近点覆盖。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def findRadius(self, houses, heaters):
        heaters.sort()
        best = 0
        for x in houses:
            i = bisect_left(heaters, x)
            left = x - heaters[i - 1] if i else float("inf")
            right = heaters[i] - x if i < len(heaters) else float("inf")
            best = max(best, min(left, right))
        return best
```

时间为 O((m+n) log(n+1))，n 为供暖点数量，辅助空间为 O(n)，用于排序。

## 边界与验证

房屋超出所有供暖点范围时只有一侧有候选。供暖点与房屋重合时距离为零。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
