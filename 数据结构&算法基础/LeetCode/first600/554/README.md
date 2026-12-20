# 554. 砖墙

中等 · 算法 · [原题](https://leetcode.cn/problems/brick-wall/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../553/README.md) · [下一题](../555/README.md)

用一条竖线穿过砖墙，从内部砖缝经过的行不计，求最少穿砖数。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/brick-wall/submissions/764054740/) | 89/89 | 11 ms | 45.43% | 22.6 MB | 28.53% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/brick-wall/submissions/764161361/) | 89/89 | 8 ms | 62.95% | 22.7 MB | 14.76% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 统计内部砖缝的横坐标

逐行累积砖宽，记录每个内部边界的出现次数，再用总行数减去最多对齐的边界数。

### 为什么成立

每行的前缀和严格递增，给定坐标每行最多贡献一条砖缝。在砖缝之外画线会穿过所有行，因此选择频次最大的内部边界即可。

时间复杂度为 `O(B)，B 为砖块总数`，辅助空间为 `O(d)，d 为不同内部接缝坐标数`。

### 边界条件

不能利用左右外边界。所有行都没有内部砖缝时，答案等于行数。

### Python 3 · 基础解

```python
from collections import Counter


class Solution:
    def leastBricks(self, wall):
        cuts = Counter()
        for row in wall:
            pos = 0
            for i in range(len(row) - 1):
                pos += row[i]
                cuts[pos] += 1
        return len(wall) - max(cuts.values(), default=0)
```

## 用累计宽度流统计内部砖缝

每行略去最后一块后求累计宽度，把所有行得到的内部砖缝位置串成一个迭代流并统计频次。

每行砖宽严格为正，同一横坐标在该行最多出现一次。最高频次就是竖线能同时经过的最多内部砖缝，减去这些行就得到穿砖数。

时间为 O(B) 期望时间，B 为砖块数，辅助空间为 O(u+w)，u 为不同缝位置数，w 为行内最大砖数。不包含外墙两侧。所有行都只有一块砖时没有内部缝，默认频次为零。

### Python 3 · 对照解

```python
from collections import Counter
from itertools import accumulate, chain


class Solution:
    def leastBricks(self, wall):
        counts = Counter(chain.from_iterable(accumulate(row[:-1]) for row in wall))
        return len(wall) - max(counts.values(), default=0)
```

## C++ 与 Java 的实现细节

逐行累积砖宽，仅把内部接缝登记到哈希表，排除整面墙的右边缘。总行数减最多接缝重合数就是最少穿砖数。期望时间 O(砖块总数)，空间 O(不同接缝数)。

### C++

```cpp
class Solution {
public:
    int leastBricks(vector<vector<int>>& wall) {
        unordered_map<int, int> cnt;
        int best = 0;
        for (auto& row : wall) {
            int p = 0;
            for (int i = 0; i + 1 < row.size(); i++) {
                p += row[i];
                best = max(best, ++cnt[p]);
            }
        }
        return wall.size() - best;
    }
};
```

### Java

```java
class Solution {
    public int leastBricks(List<List<Integer>> wall) {
        Map<Integer, Integer> count = new HashMap<>();
        int best = 0;
        for (var row : wall) {
            int p = 0;
            for (int i = 0; i + 1 < row.size(); i++) {
                p += row.get(i);
                best = Math.max(best, count.merge(p, 1, Integer::sum));
            }
        }
        return wall.size() - best;
    }
}
```

## 本地复核

基础解 通过 2 + 50 组、对照解 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
