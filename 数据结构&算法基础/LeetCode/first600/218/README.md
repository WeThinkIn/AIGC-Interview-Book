# 218. 天际线问题

困难 · 算法 · [原题](https://leetcode.cn/problems/the-skyline-problem/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../217/README.md) · [下一题](../219/README.md)

求一组矩形建筑从左往右观察到的天际线转折点。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/the-skyline-problem/submissions/764042504/) | 45/45 | 23 ms | 67.93% | 26.4 MB | 49.45% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/the-skyline-problem/submissions/764158913/) | 45/45 | 19 ms | 94.21% | 24.8 MB | 95.79% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按建筑端点扫描并延迟删除失效高度

只扫描不同的左右端点。建筑按左端点有序，依次把新建筑的负高度和右端点放进堆，反复弹掉已经结束的堆顶。

### 为什么成立

两相邻端点之间覆盖的建筑不变。清理完失效堆顶后，最高的有效建筑必在堆顶，其余过期记录不会影响当前最大值。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

同一横坐标的开始和结束应一次处理，只在高度确实改变时输出。右端点本身已不被该建筑覆盖。

### Python 3 · 基础解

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

## 只跳到下一栋楼的左端或最高楼的右端

利用建筑已按左边界排列的条件，合并扫描下一个新楼起点与当前最高楼的终点。跳过不会改变天际线的低楼终点。

两个候选事件之间既不会有新楼出现，最高的现有建筑也未结束，轮廓高度不会变化。事件发生后清除失效堆顶，剩余堆顶即为新高度。

时间为 O(n log n)，辅助空间为 O(n)。同一横坐标上的起点必须一起入堆，再清除在该坐标结束的楼。只有高度变化才写入答案。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

按题面已排序的左端点推进。下一事件取下一栋楼的起点与当前最高楼的终点中更早者。先处理同坐标所有起点，再弹出失效堆顶，只有高度改变才输出。时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> getSkyline(vector<vector<int>>& buildings) {
        priority_queue<pair<int, int>> active;
        vector<vector<int>> ans;
        int i = 0, n = buildings.size();
        while (i < n || !active.empty()) {
            int x = i < n ? buildings[i][0] : INT_MAX;
            if (!active.empty()) x = min(x, active.top().second);
            while (i < n && buildings[i][0] == x) {
                active.emplace(buildings[i][2], buildings[i][1]);
                i++;
            }
            while (!active.empty() && active.top().second <= x)
                active.pop();
            int h = active.empty() ? 0 : active.top().first;
            if (ans.empty() || h != ans.back()[1]) ans.push_back({x, h});
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> getSkyline(int[][] buildings) {
        PriorityQueue<int[]> active = new PriorityQueue<>((a, b) -> Integer.compare(b[2], a[2]));
        List<List<Integer>> ans = new ArrayList<>();
        int i = 0, n = buildings.length, prev = 0;
        while (i < n || !active.isEmpty()) {
            int x = i < n ? buildings[i][0] : Integer.MAX_VALUE;
            if (!active.isEmpty()) x = Math.min(x, active.peek()[1]);
            while (i < n && buildings[i][0] == x)
                active.add(buildings[i++]);
            while (!active.isEmpty() && active.peek()[1] <= x)
                active.poll();
            int h = active.isEmpty() ? 0 : active.peek()[2];
            if (h != prev) {
                ans.add(Arrays.asList(x, h));
                prev = h;
            }
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
