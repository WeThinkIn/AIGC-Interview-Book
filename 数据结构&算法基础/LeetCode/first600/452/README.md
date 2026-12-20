# 452. 用最少数量的箭引爆气球

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-number-of-arrows-to-burst-balloons/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../451/README.md) · [下一题](../453/README.md)

求至少选多少个横坐标，才能使每个闭区间都包含一个选中的坐标。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/minimum-number-of-arrows-to-burst-balloons/submissions/764050154/) | 51/51 | 79 ms | 69.94% | 52.5 MB | 35.59% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/minimum-number-of-arrows-to-burst-balloons/submissions/764160466/) | 51/51 | 66 ms | 93.78% | 52.4 MB | 60.70% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在最早结束的未覆盖区间右端放点

按右端点从小到大排列区间。若最近一次选择的坐标还在当前区间内就跳过，否则选择当前区间的右端点。

### 为什么成立

最早结束的区间必须被某个点覆盖。把这个点右移到该区间右端，不会超出任何后续区间的右端，也不会失去已经覆盖的后续区间。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)，用于排序`。

### 边界条件

两个区间只在端点相接时仍能共用一个点。排序会改写原数组。

### Python 3 · 基础解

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

## 按左端排序，连续收紧公共交集

从左到右处理气球，保留当前组最靠左的右端点。新区间仍与公共部分相交时缩小右界，否则另起一组。

同组起点递增，只要当前左端不超过迄今最小右端，就存在一支箭同时命中整组。下一起点超出时，有一个旧气球与后续所有气球都不相交，必须另用一箭。

时间为 O(n log n)，辅助空间为 O(n)，来自排序。闭区间在端点相接时仍能共用。题目保证至少有一个气球。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

优先在最早结束的气球右端点射箭。后续气球若左端点仍等于该位置，则仍能被射中。排序直接比较端点以免相减溢出。时间 O(n log n)，C++ 排序栈 O(log n)，Java 对象排序可用 O(n) 空间。

### C++

```cpp
class Solution {
public:
    int findMinArrowShots(vector<vector<int>>& points) {
        sort(points.begin(), points.end(),
             [](const auto& a, const auto& b) { return a[1] < b[1]; });
        int arrows = 0, end = 0;
        for (auto& p : points)
            if (arrows == 0 || p[0] > end) {
                arrows++;
                end = p[1];
            }
        return arrows;
    }
};
```

### Java

```java
class Solution {
    public int findMinArrowShots(int[][] points) {
        Arrays.sort(points, (a, b) -> Integer.compare(a[1], b[1]));
        int arrows = 0, end = 0;
        for (int[] p : points)
            if (arrows == 0 || p[0] > end) {
                arrows++;
                end = p[1];
            }
        return arrows;
    }
}
```

## 本地复核

基础解 通过 3 + 65 组、对照解 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
