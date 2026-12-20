# 469. 凸多边形

中等 · 算法 · [原题](https://leetcode.cn/problems/convex-polygon/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../468/README.md) · [下一题](../470/README.md)

判断按边界顺序给出的简单多边形是否为凸多边形。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0469.Convex%20Polygon/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 检查相邻边的叉积方向

依次取每个顶点的入边、出边，计算叉积，记录第一个非零转向并检查后续方向。

### 为什么成立

简单多边形出现凹角时局部转向与外边界方向相反。所有非平角转向一致即不存在凹角。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

叉积为零对应共线点，不能用它覆盖已有方向。首尾两处转角也必须检查。

### Python 3

```python
class Solution:
    def isConvex(self, points):
        n = len(points)
        sign = 0
        for i, (x, y) in enumerate(points):
            a, b = points[i - 1]
            c, d = points[(i + 1) % n]
            cross = (x - a) * (d - y) - (y - b) * (c - x)
            if cross * sign < 0:
                return False
            if cross:
                sign = cross
        return True
```

## C++ 与 Java 的实现细节

按题面给出的简单多边形顺序检查相邻两条边的叉积。共线时跳过，其他转向必须同号。坐标计算提升到 64 位。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isConvex(vector<vector<int>>& points) {
        int sign = 0, n = points.size();
        for (int i = 0; i < n; i++) {
            auto& a = points[i];
            auto& b = points[(i + 1) % n];
            auto& c = points[(i + 2) % n];
            long long cross =
                1LL * (b[0] - a[0]) * (c[1] - b[1]) - 1LL * (b[1] - a[1]) * (c[0] - b[0]);
            if (!cross) continue;
            int dir = cross > 0 ? 1 : -1;
            if (sign && sign != dir) return false;
            sign = dir;
        }
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isConvex(List<List<Integer>> points) {
        int sign = 0, n = points.size();
        for (int i = 0; i < n; i++) {
            var a = points.get(i);
            var b = points.get((i + 1) % n);
            var c = points.get((i + 2) % n);
            long cross = (long) (b.get(0) - a.get(0)) * (c.get(1) - b.get(1))
                - (long) (b.get(1) - a.get(1)) * (c.get(0) - b.get(0));
            if (cross == 0) continue;
            int dir = cross > 0 ? 1 : -1;
            if (sign != 0 && sign != dir) return false;
            sign = dir;
        }
        return true;
    }
}
```

## 本地复核

Python 3 通过 6 项断言、C++ 通过 0 + 6 组、Java 通过 0 + 6 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
