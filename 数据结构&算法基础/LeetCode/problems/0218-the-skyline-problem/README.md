# 218. 天际线问题

[力扣中国站原题](https://leetcode.cn/problems/the-skyline-problem/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/the-skyline-problem/submissions/764158913/)已核对 45/45 个用例。运行时间 19 ms，击败 **94.21%**，内存 24.8 MB，击败 95.79%。 [查看同语言对比](../../官方判题.md)

求一组矩形建筑从左往右观察到的天际线转折点。

## 按建筑端点扫描并延迟删除失效高度

只扫描不同的左右端点。建筑按左端点有序，依次把新建筑的负高度和右端点放进堆，反复弹掉已经结束的堆顶。

## 为什么成立

两相邻端点之间覆盖的建筑不变。清理完失效堆顶后，最高的有效建筑必在堆顶，其余过期记录不会影响当前最大值。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def getSkyline(self, buildings):
        xs = sorted({x for l, r, _ in buildings for x in (l, r)})
        heap, result = [], []
        i = 0
        for x in xs:
            while i < len(buildings) and buildings[i][0] == x:
                l, r, h = buildings[i]
                heappush(heap, (-h, r))
                i += 1
            while heap and heap[0][1] <= x:
                heappop(heap)
            y = -heap[0][0] if heap else 0
            if not result or y != result[-1][1]:
                result.append([x, y])
        return result
```

时间为 O(n log n)，辅助空间为 O(n)。

## 对照实现 · 只跳到下一栋楼的左端或最高楼的右端

利用建筑已按左边界排列的条件，合并扫描下一个新楼起点与当前最高楼的终点。跳过不会改变天际线的低楼终点。

两个候选事件之间既不会有新楼出现，最高的现有建筑也未结束，轮廓高度不会变化。事件发生后清除失效堆顶，剩余堆顶即为新高度。

时间为 O(n log n)，辅助空间为 O(n)。同一横坐标上的起点必须一起入堆，再清除在该坐标结束的楼。只有高度变化才写入答案。

```python
from heapq import heappush, heappop


class Solution:
    def getSkyline(self, buildings):
        ans = []
        heap = []
        i = 0
        n = len(buildings)
        while i < n or heap:
            if i < n and (not heap or buildings[i][0] <= heap[0][1]):
                x = buildings[i][0]
                while i < n and buildings[i][0] == x:
                    _, r, h = buildings[i]
                    heappush(heap, (-h, r))
                    i += 1
            else:
                x = heap[0][1]
            while heap and heap[0][1] <= x:
                heappop(heap)
            h = -heap[0][0] if heap else 0
            if not ans or ans[-1][1] != h:
                ans.append([x, h])
        return ans
```

## 边界与验证

同一横坐标的开始和结束应一次处理，只在高度确实改变时输出。右端点本身已不被该建筑覆盖。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
