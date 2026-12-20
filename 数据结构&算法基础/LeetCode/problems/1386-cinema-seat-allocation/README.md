# 1386. 安排电影院座位

[力扣中国站原题](https://leetcode.cn/problems/cinema-seat-allocation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每组四人需在同一行连坐，只能按规定跨过道，求最多可安排多少组。

## 稀疏记录被占座的八个有效位置

每行可用的四座组合只有 2 至 5、4 至 7 和 6 至 9。仅为其中有预订的行保存位掩码，其他行直接各计两组。

## 为什么成立

两组同时入座只能占用左右两块，刚好覆盖中间八席。八席中存在预订时最多再放一组，检查三个掩码能否完整空出即可。

## Python 3 实现

```python
class Solution:
    def maxNumberOfFamilies(self, n, reservedSeats):
        masks = {}
        for r, c in reservedSeats:
            if 2 <= c <= 9:
                masks[r] = masks.get(r, 0) | 1 << (c - 2)
        ans = 2 * (n - len(masks))
        for mask in masks.values():
            if mask & 15 == 0 or mask & 240 == 0 or mask & 60 == 0:
                ans += 1
        return ans
```

时间为 O(r) 期望，r 为已预订座位数，辅助空间为 O(min(n,r))。

## 边界与验证

第 1 和第 10 座的预订不影响安排。行数很大，不能为每一行分配数组。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 位运算 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
