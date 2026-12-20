# 2276. 统计区间中的整数数目

[力扣中国站原题](https://leetcode.cn/problems/count-integers-in-intervals/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

不断加入闭整数区间，随时查询所有已加入区间的并集包含多少个整数。

## 用紧凑数组存放动态开点线段树

从覆盖一到十亿的根区间开始，只为访问过的子段分配节点。完整覆盖就把计数改成区间长度，部分覆盖时递归更新相交的子段，再把左右计数相加。

## 为什么成立

左右子段互斥且并起来是父段，所以相加不会重复计数。已经全部覆盖的区间不会再失去任何点，可以直接停止。根节点始终保存整个并集大小。

## Python 3 实现

```python
from array import array


class CountIntervals:
    def __init__(self):
        self.left = array("I", [0, 0])
        self.right = array("I", [0, 0])
        self.size = array("I", [0, 0])

    def _node(self):
        idx = len(self.size)
        self.left.append(0)
        self.right.append(0)
        self.size.append(0)
        return idx

    def add(self, left, right):
        L, R, S = self.left, self.right, self.size

        def cover(p, a, b):
            if S[p] == b - a + 1:
                return
            if left <= a and b <= right:
                S[p] = b - a + 1
                return
            middle = (a + b) // 2
            if left <= middle:
                if not L[p]:
                    L[p] = self._node()
                cover(L[p], a, middle)
            if right > middle:
                if not R[p]:
                    R[p] = self._node()
                cover(R[p], middle + 1, b)
            S[p] = S[L[p]] + S[R[p]]

        cover(1, 1, 10**9)

    def count(self):
        return self.size[1]
```

时间为 添加 O(log U)，查询 O(1)，U 为坐标上界，辅助空间为 O(q log U)，q 为添加次数。

## 边界与验证

零号节点表示空子树，计数恒为零。只增不删，整段覆盖后无需下传标记。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 线段树 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
