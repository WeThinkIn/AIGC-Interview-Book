# 1503. 所有蚂蚁掉下来前的最后一刻

[力扣中国站原题](https://leetcode.cn/problems/last-moment-before-all-ants-fall-out-of-a-plank/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

蚂蚁在木板上匀速行走，相遇就掉头，求最后一只掉落的时刻。

## 把相遇掉头视为交换身份

忽略个体名称，将两只蚂蚁相遇后交换方向看作彼此直穿。向左落下需要当前位置的时间，向右则是板长减去位置。

## 为什么成立

两只蚂蚁速度大小相同，相遇后两条轨迹的无序集合和穿过时完全相同。因此各次掉落的时刻不变，取最晚时刻即可。

## Python 3 实现

```python
class Solution:
    def getLastMoment(self, n, left, right):
        return max(max(left, default=0), n - min(right, default=n))
```

时间为 O(L+R)，辅助空间为 O(1)。

## 边界与验证

某个方向可以没有蚂蚁。已经在端点并向外走的蚂蚁于零时刻掉落。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

脑筋急转弯 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
