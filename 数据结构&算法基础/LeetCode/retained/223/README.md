# 223. 矩形面积

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/223/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 按两端的相对顺序计算交集

分别交换横轴、纵轴上的两段投影，使第一段起点靠左。这样两段重叠的起点一定是第二段起点。较早结束的端点若不超过它，两段没有正长度的交集。最后减去重复计算的面积。每个轴只有固定次数的比较，时间和辅助空间均为 O(1)。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def computeArea(self, ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
        area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1)
        if ax1 > bx1:
            ax2, bx1, bx2 = bx2, ax1, ax2
        if ax2 <= bx1:
            return area
        if ay1 > by1:
            ay2, by1, by2 = by2, ay1, ay2
        if ay2 <= by1:
            return area
        return area - ((ax2 if ax2 < bx2 else bx2) - bx1) * (
            (ay2 if ay2 < by2 else by2) - by1
        )
```
