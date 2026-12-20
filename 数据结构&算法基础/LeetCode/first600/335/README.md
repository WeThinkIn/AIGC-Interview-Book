# 335. 路径交叉

困难 · 算法 · [原题](https://leetcode.cn/problems/self-crossing/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../334/README.md) · [下一题](../336/README.md)

从原点起每步逆时针转九十度，判断走过的路径是否发生交叉或相接。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/self-crossing/submissions/764045043/) | 31/31 | 35 ms | 58.90% | 28.9 MB | 38.36% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/self-crossing/submissions/764159124/) | 31/31 | 9 ms | 90.54% | 28.7 MB | 66.22% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 分类检查最近六条线段

扫描第 i 条线段，分别检查它与第 i−3 条的垂直相交、与第 i−4 条的共线重叠，以及向内折返时与第 i−5 条的相交。

### 为什么成立

未相交前路径只能一直向外扩张，或转为向内收缩。扩张时到达旧边必须先碰最近一圈，收缩时越过内圈也会先触及最近边。投影到当前方向与其垂直方向，三种首次接触分别对应代码中的区间关系。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

端点接触也算相交，等长条件不能省略。检查前四条和前五条时须先确认下标存在。

### Python 3 · 基础解

```python
class Solution:
    def isSelfCrossing(self, distance):
        d = distance
        for i in range(3, len(d)):
            if d[i] >= d[i - 2] and d[i - 1] <= d[i - 3]:
                return True
            if i >= 4 and d[i - 1] == d[i - 3] and d[i] + d[i - 4] >= d[i - 2]:
                return True
            if (
                i >= 5
                and d[i - 2] >= d[i - 4]
                and d[i] + d[i - 4] >= d[i - 2]
                and d[i - 3] >= d[i - 1]
                and d[i - 1] + d[i - 5] >= d[i - 3]
            ):
                return True
        return False
```

## 找到螺旋由外扩转向内收的拐点

先跳过一直向外扩张的线段。在首次不能外扩处，判断下一条边能否越过前一圈的边界，随后只允许严格收缩。

外扩时每条边都跨过上一条同向轴的覆盖范围。转向内收时如果当前边已经抵达更早一圈，下一条边的可用宽度要减去那一圈对应的边长。进入内部以后，只要某条边不再严格缩短就会接触旧边。

时间为 O(n)，辅助空间为 O(1)。转折发生在第四段时只能与第二段等长才需缩窄。端点接触也算相交。

### Python 3 · 对照解

```python
class Solution:
    def isSelfCrossing(self, distance):
        d = distance
        n = len(d)
        i = 2
        while i < n and d[i] > d[i - 2]:
            i += 1
        if i >= n:
            return False
        if (i == 3 and d[i] == d[i - 2]) or (i >= 4 and d[i] + d[i - 4] >= d[i - 2]):
            if i + 1 < n and d[i + 1] >= d[i - 1] - d[i - 3]:
                return True
            i += 1
        i += 1
        while i < n and d[i] < d[i - 2]:
            i += 1
        return i < n
```

## C++ 与 Java 的实现细节

每次都是左转。依次检查新边与前三条、前四条和前五条边相交的三种局部形态，端点接触也计入。若此前始终没有相交，这些形态覆盖向内盘旋及由外向内的过渡。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isSelfCrossing(vector<int>& distance) {
        for (int i = 3; i < distance.size(); i++) {
            if (distance[i] >= distance[i - 2] && distance[i - 1] <= distance[i - 3]) return true;
            if (i >= 4 && distance[i - 1] == distance[i - 3] &&
                distance[i] + distance[i - 4] >= distance[i - 2])
                return true;
            if (i >= 5 && distance[i - 2] >= distance[i - 4] &&
                distance[i - 1] <= distance[i - 3] &&
                distance[i - 1] + distance[i - 5] >= distance[i - 3] &&
                distance[i] + distance[i - 4] >= distance[i - 2])
                return true;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean isSelfCrossing(int[] distance) {
        for (int i = 3; i < distance.length; i++) {
            if (distance[i] >= distance[i - 2] && distance[i - 1] <= distance[i - 3]) return true;
            if (i >= 4 && distance[i - 1] == distance[i - 3]
                && distance[i] + distance[i - 4] >= distance[i - 2])
                return true;
            if (i >= 5 && distance[i - 2] >= distance[i - 4] && distance[i - 1] <= distance[i - 3]
                && distance[i - 1] + distance[i - 5] >= distance[i - 3]
                && distance[i] + distance[i - 4] >= distance[i - 2])
                return true;
        }
        return false;
    }
}
```

## 本地复核

基础解 通过 3 + 804 组、对照解 通过 3 + 804 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
