# 356. 直线镜像

中等 · 算法 · [原题](https://leetcode.cn/problems/line-reflection/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../355/README.md) · [下一题](../357/README.md)

判断点集是否关于某条竖直直线左右对称。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0356.Line%20Reflection/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 由横坐标两端锁定反射轴

找最左和最右横坐标之和，作为对称轴横坐标的两倍。将每个点按该轴反射，检查结果是否仍在集合里。

### 为什么成立

最左点反射后必须落在最右位置，因此对称轴唯一。反射是自身的逆，逐点封闭就保证两个方向都能匹配。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(n)`。

### 边界条件

重复坐标按同一几何点处理。用两倍坐标可准确表达半整数对称轴。

### Python 3

```python
class Solution:
    def isReflected(self, points):
        points = set(map(tuple, points))
        twice = min(x for x, y in points) + max(x for x, y in points)
        return all((twice - x, y) in points for x, y in points)
```

## C++ 与 Java 的实现细节

若存在竖直对称轴，最小横坐标与最大横坐标必然互为镜像。用它们的和表示两倍轴坐标，查找每个点对应的镜像点。重复点按集合处理，期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool isReflected(vector<vector<int>>& points) {
        if (points.empty()) return true;
        auto code = [](int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); };
        unordered_set<uint64_t> seen;
        int lo = INT_MAX, hi = INT_MIN;
        for (auto& p : points) {
            lo = min(lo, p[0]);
            hi = max(hi, p[0]);
            seen.insert(code(p[0], p[1]));
        }
        for (auto& p : points)
            if (!seen.count(code(lo + hi - p[0], p[1]))) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    private long key(int a, int b) {
        return ((long) a << 32) | (b & 0xffffffffL);
    }
    public boolean isReflected(int[][] points) {
        Set<Long> set = new HashSet<>();
        int lo = Integer.MAX_VALUE, hi = Integer.MIN_VALUE;
        for (int[] p : points) {
            lo = Math.min(lo, p[0]);
            hi = Math.max(hi, p[0]);
            set.add(key(p[0], p[1]));
        }
        for (int[] p : points)
            if (!set.contains(key(lo + hi - p[0], p[1]))) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 4 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
