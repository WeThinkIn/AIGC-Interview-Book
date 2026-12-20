# 452. 用最少数量的箭引爆气球

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-arrows-to-burst-balloons/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/minimum-number-of-arrows-to-burst-balloons/submissions/764160466/)已核对 51/51 个用例。运行时间 66 ms，击败 **93.78%**，内存 52.4 MB，击败 60.70%。 [查看同语言对比](../../官方判题.md)

求至少选多少个横坐标，才能使每个闭区间都包含一个选中的坐标。

## 在最早结束的未覆盖区间右端放点

按右端点从小到大排列区间。若最近一次选择的坐标还在当前区间内就跳过，否则选择当前区间的右端点。

## 为什么成立

最早结束的区间必须被某个点覆盖。把这个点右移到该区间右端，不会超出任何后续区间的右端，也不会失去已经覆盖的后续区间。

## Python 3 实现

```python
class Solution:
    def findMinArrowShots(self, points):
        points.sort(key=lambda p: p[1])
        last = float("-inf")
        ans = 0
        for x, y in points:
            if x > last:
                last = y
                ans += 1
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 对照实现 · 按左端排序，连续收紧公共交集

从左到右处理气球，保留当前组最靠左的右端点。新区间仍与公共部分相交时缩小右界，否则另起一组。

同组起点递增，只要当前左端不超过迄今最小右端，就存在一支箭同时命中整组。下一起点超出时，有一个旧气球与后续所有气球都不相交，必须另用一箭。

时间为 O(n log n)，辅助空间为 O(n)，来自排序。闭区间在端点相接时仍能共用。题目保证至少有一个气球。

```python
from operator import itemgetter


class Solution:
    def findMinArrowShots(self, points):
        points.sort(key=itemgetter(0))
        end = points[0][1]
        count = 1
        for left, right in points:
            if left > end:
                count += 1
                end = right
            elif right < end:
                end = right
        return count
```

## 边界与验证

两个区间只在端点相接时仍能共用一个点。排序会改写原数组。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
