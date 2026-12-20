# 2141. 同时运行 N 台电脑的最长时间

[力扣中国站原题](https://leetcode.cn/problems/maximum-running-time-of-n-computers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

若电池可以在整数时刻任意换机，求所有电脑同时工作的最长整分钟数。

## 逐个剔除超过平均供电时长的电池

先按电量排序。若最大电池超过总电量除以电脑数所得的上界，就固定用它单独服务一台电脑，再计算剩余平均值。

## 为什么成立

运行 T 分钟时每块电池最多贡献 T 分钟，超出上界的电池必可独占一台，其他电池须独自承担剩余需求。最后每块电池都不超过新平均值的下取整，可把所需电量依次切入长度为 T 的各台时间段。跨界电池的两段时间不重叠，故该上界可达。

## Python 3 实现

```python
class Solution:
    def maxRunTime(self, n, batteries):
        batteries.sort()
        total = sum(batteries)
        i = len(batteries) - 1
        while batteries[i] > total // n:
            total -= batteries[i]
            n -= 1
            i -= 1
        return total // n
```

时间为 O(m log m)，m 为电池数，辅助空间为 O(m)，来自排序。

## 边界与验证

电池数不少于电脑数。只剩一台时任一电池都不会超过总电量，循环必然停止。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
