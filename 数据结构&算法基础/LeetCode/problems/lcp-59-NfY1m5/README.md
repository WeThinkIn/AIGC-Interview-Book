# LCP 59. 搭桥过河

[力扣中国站原题](https://leetcode.cn/problems/NfY1m5/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每根浮木可以沿河平移，代价为移动距离，要求依次相邻的浮木都有交集，求最低总代价。

## 用双堆维护分段线性凸函数的拐点

以最后一根的左端点为变量，最小总代价是分段线性凸函数。两堆分别保存形如 max(0,a−x) 和 max(0,x−b) 的拐点。加入一根浮木，左堆整体向左移当前跨度，右堆整体向右移前一根跨度，再加上新浮木的绝对移动距离。

## 为什么成立

若新左端点为 x，旧左端点可取区间为 [x−前一跨度,x+当前跨度]。在此区间对旧函数取最小值，等价于向两边平移两类拐点。增加绝对值时，若新位置越过原最小区间，就把越出的距离计入答案，并在双堆间交换一个拐点。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def buildBridge(self, num, wood):
        x, y = wood[0]
        left, right = [-x], [x]
        lo = hi = ans = 0
        previous = y - x
        for i in range(1, len(wood)):
            x, y = wood[i]
            lo -= y - x
            hi += previous
            previous = y - x
            a, b = lo - left[0], hi + right[0]
            if x < a:
                ans += a - x
                heappop(left)
                heappush(left, lo - x)
                heappush(left, lo - x)
                heappush(right, a - hi)
            elif x > b:
                ans += x - b
                heappop(right)
                heappush(right, x - hi)
                heappush(right, x - hi)
                heappush(left, lo - b)
            else:
                heappush(left, lo - x)
                heappush(right, x - hi)
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

跨度是右端减左端。即使中间函数允许位置越界，也能把每根浮木向河内平移到最近合法位置，原来相交的相邻浮木仍相交，且不会增大移动代价。

本地通过 3 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
