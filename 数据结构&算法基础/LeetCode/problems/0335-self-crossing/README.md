# 335. 路径交叉

[力扣中国站原题](https://leetcode.cn/problems/self-crossing/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/self-crossing/submissions/764159124/)已核对 31/31 个用例。运行时间 9 ms，击败 **90.54%**，内存 28.7 MB，击败 66.22%。 [查看同语言对比](../../官方判题.md)

从原点起每步逆时针转九十度，判断走过的路径是否发生交叉或相接。

## 分类检查最近六条线段

扫描第 i 条线段，分别检查它与第 i−3 条的垂直相交、与第 i−4 条的共线重叠，以及向内折返时与第 i−5 条的相交。

## 为什么成立

未相交前路径只能一直向外扩张，或转为向内收缩。扩张时到达旧边必须先碰最近一圈，收缩时越过内圈也会先触及最近边。投影到当前方向与其垂直方向，三种首次接触分别对应代码中的区间关系。

## Python 3 实现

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

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 找到螺旋由外扩转向内收的拐点

先跳过一直向外扩张的线段。在首次不能外扩处，判断下一条边能否越过前一圈的边界，随后只允许严格收缩。

外扩时每条边都跨过上一条同向轴的覆盖范围。转向内收时如果当前边已经抵达更早一圈，下一条边的可用宽度要减去那一圈对应的边长。进入内部以后，只要某条边不再严格缩短就会接触旧边。

时间为 O(n)，辅助空间为 O(1)。转折发生在第四段时只能与第二段等长才需缩窄。端点接触也算相交。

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

## 边界与验证

端点接触也算相交，等长条件不能省略。检查前四条和前五条时须先确认下标存在。

本地通过 3 组公开输入和 804 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
