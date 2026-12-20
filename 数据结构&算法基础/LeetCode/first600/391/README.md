# 391. 完美矩形

困难 · 算法 · [原题](https://leetcode.cn/problems/perfect-rectangle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../390/README.md) · [下一题](../392/README.md)

判断所有小矩形是否无重叠且无缺口地覆盖一个大矩形。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/perfect-rectangle/submissions/764047269/) | 52/52 | 29 ms | 76.67% | 24.7 MB | 58.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用角点奇偶与面积同时验证

累计小矩形面积并维护外接矩形。对每个角点做一次集合翻转，使最终只留下出现奇数次的角。

### 为什么成立

在所有横纵边界组成的小格上，覆盖次数的奇偶性等于左下方向角点翻转的二维前缀异或。若仅余外框四角，每个内部小格都被覆盖奇数次，至少一次。总面积再与外框相等就排除了多覆盖。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

仅比较面积无法排除重叠面积与空洞面积相互抵消。仅核对角点也可能漏掉额外的成对覆盖。

### Python 3

```python
class Solution:
    def isRectangleCover(self, rectangles):
        area = 0
        corners = set()
        left = bottom = float("inf")
        right = top = float("-inf")
        for x, y, u, v in rectangles:
            left = min(left, x)
            bottom = min(bottom, y)
            right = max(right, u)
            top = max(top, v)
            area += (u - x) * (v - y)
            corners.symmetric_difference_update(((x, y), (x, v), (u, y), (u, v)))
        return area == (right - left) * (top - bottom) and corners == {
            (left, bottom),
            (left, top),
            (right, bottom),
            (right, top),
        }
```

## C++ 与 Java 的实现细节

每个矩形的四角分别切换奇偶状态。完整覆盖只能留下外框的四个角，同时面积总和必须和外框一致。将横纵坐标打包为独立的 32 位字段，面积使用 64 位。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool isRectangleCover(vector<vector<int>>& rectangles) {
        using Key = uint64_t;
        auto key = [](int x, int y) { return (uint64_t(uint32_t(x)) << 32) | uint32_t(y); };
        unordered_set<Key> odd;
        long long area = 0;
        int l = INT_MAX, b = INT_MAX, r = INT_MIN, t = INT_MIN;
        for (auto& v : rectangles) {
            l = min(l, v[0]);
            b = min(b, v[1]);
            r = max(r, v[2]);
            t = max(t, v[3]);
            area += 1LL * (v[2] - v[0]) * (v[3] - v[1]);
            for (int x : {v[0], v[2]})
                for (int y : {v[1], v[3]}) {
                    auto k = key(x, y);
                    if (!odd.insert(k).second) odd.erase(k);
                }
        }
        return area == 1LL * (r - l) * (t - b) && odd.size() == 4 && odd.count(key(l, b)) &&
               odd.count(key(l, t)) && odd.count(key(r, b)) && odd.count(key(r, t));
    }
};
```

### Java

```java
class Solution {
    private long key(int x, int y) {
        return ((long) x << 32) | (y & 0xffffffffL);
    }
    public boolean isRectangleCover(int[][] rectangles) {
        Set<Long> odd = new HashSet<>();
        long area = 0;
        int l = Integer.MAX_VALUE, b = l, r = Integer.MIN_VALUE, t = r;
        for (int[] v : rectangles) {
            l = Math.min(l, v[0]);
            b = Math.min(b, v[1]);
            r = Math.max(r, v[2]);
            t = Math.max(t, v[3]);
            area += (long) (v[2] - v[0]) * (v[3] - v[1]);
            for (int i = 0; i < 4; i += 2)
                for (int j = 1; j < 4; j += 2) {
                    long k = key(v[i], v[j]);
                    if (!odd.add(k)) odd.remove(k);
                }
        }
        return area == (long) (r - l) * (t - b) && odd.size() == 4 && odd.contains(key(l, b))
            && odd.contains(key(l, t)) && odd.contains(key(r, b)) && odd.contains(key(r, t));
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
