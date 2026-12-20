# 447. 回旋镖的数量

中等 · 算法 · [原题](https://leetcode.cn/problems/number-of-boomerangs/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../446/README.md) · [下一题](../448/README.md)

统计三个不同点组成的有序三元组，要求后两点到第一点距离相同。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/number-of-boomerangs/submissions/764049847/) | 32/32 | 370 ms | 91.67% | 19.2 MB | 48.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 固定中心按平方距离统计有序点对

依次以每个点为中心，计算其余点到中心的距离平方。新点与该距离下已有的每个点都能形成两种顺序。

### 为什么成立

若某个距离原有 k 个点，新点恰好增加 2k 个有序点对。按出现次序累加等价于为最终频数 m 计入 m(m−1)。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)`。

### 边界条件

输入点互异，因此距离零只出现一次，不会产生点对。平方距离避免开方带来的误差。

### Python 3

```python
class Solution:
    def numberOfBoomerangs(self, points):
        ans = 0
        for x, y in points:
            freq = {}
            for a, b in points:
                d = (a - x) ** 2 + (b - y) ** 2
                count = freq.get(d, 0)
                ans += 2 * count
                freq[d] = count + 1
        return ans
```

## C++ 与 Java 的实现细节

逐个固定中心，按距离平方统计已扫描点数。同距离已有 k 个点时，当前点能新增 2k 个有序组合。避免开平方产生精度问题。期望时间 O(n²)，辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    int numberOfBoomerangs(vector<vector<int>>& points) {
        int ans = 0;
        unordered_map<int, int> count;
        count.reserve(points.size());
        for (const auto& p : points) {
            count.clear();
            for (const auto& q : points) {
                int x = q[0] - p[0], y = q[1] - p[1];
                ans += 2 * count[x * x + y * y]++;
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int numberOfBoomerangs(int[][] points) {
        int ans = 0;
        Map<Integer, Integer> count = new HashMap<>();
        for (int[] p : points) {
            count.clear();
            for (int[] q : points) {
                int x = q[0] - p[0], y = q[1] - p[1], d = x * x + y * y;
                int k = count.getOrDefault(d, 0);
                ans += 2 * k;
                count.put(d, k + 1);
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
