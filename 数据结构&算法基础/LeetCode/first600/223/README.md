# 223. 矩形面积

中等 · 算法 · [原题](https://leetcode.cn/problems/rectangle-area/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../222/README.md) · [下一题](../224/README.md)

求两个边平行于坐标轴的矩形的总覆盖面积。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/rectangle-area/submissions/764042749/) | 3080/3080 | 3 ms | 42.41% | 19.1 MB | 82.88% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/rectangle-area/submissions/764145293/) | 3080/3080 | 2 ms | 49.61% | 19 MB | 97.29% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 投影求交后做容斥

先把两个矩形的面积相加，再算出横纵两个投影区间的交长，用它们的乘积扣除重叠部分。

### 为什么成立

任一点同时位于两个矩形内，等价于横纵坐标分别位于对应投影交集中。该区域在总和里恰好多计了一次。

时间复杂度为 `O(1)`，辅助空间为 `O(1)`。

### 边界条件

投影不相交时交长取零。两个方向要分别截断，不能直接相乘再判断。

### Python 3 · 基础解

```python
class Solution:
    def computeArea(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        w = max(0, min(ax2, bx2) - max(ax1, bx1))
        h = max(0, min(ay2, by2) - max(ay1, by1))
        return (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - w * h
```

## 先排除投影分离的矩形

先求两个面积之和，若任一方向投影没有正长度交集就直接返回。重叠时，用较小的上界减去较大的下界求出每个交叠长度。

只有交叠区域在面积和中被计算两次，扣除一次就得到并集。相切时交叠面积为零。

时间为 O(1)，辅助空间为 O(1)。一个矩形退化为线段时，即使投影判定没有提前返回，计算得到的重合宽度或高度也为零。

### Python 3 · 对照解

```python
class Solution:
    def computeArea(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        total = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1)
        if ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1:
            return total
        width = (ax2 if ax2 < bx2 else bx2) - (ax1 if ax1 > bx1 else bx1)
        height = (ay2 if ay2 < by2 else by2) - (ay1 if ay1 > by1 else by1)
        return total - width * height
```

## C++ 与 Java 的实现细节

两矩形各自面积之和减去交集面积。交集的宽和高要分别截断到非负，避免两个方向都不相交时误算出正面积。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int computeArea(int ax1, int ay1, int ax2, int ay2, int bx1, int by1, int bx2, int by2) {
        int w = max(0, min(ax2, bx2) - max(ax1, bx1)), h = max(0, min(ay2, by2) - max(ay1, by1));
        return (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - w * h;
    }
};
```

### Java

```java
class Solution {
    public int computeArea(int ax1, int ay1, int ax2, int ay2, int bx1, int by1, int bx2, int by2) {
        int w = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1)),
            h = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
        return (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - w * h;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
