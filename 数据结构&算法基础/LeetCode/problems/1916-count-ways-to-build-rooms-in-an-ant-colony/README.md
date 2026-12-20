# 1916. 统计为蚁群构筑房间的不同顺序

[力扣中国站原题](https://leetcode.cn/problems/count-ways-to-build-rooms-in-an-ant-colony/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每个房间要在父房间之后构筑，求所有合法施工序列数量。

## 用子树大小的乘积计算所有合法构筑顺序

先生成父节点在孩子之前的遍历次序，倒序把子树大小累加到父节点。答案等于 n 的阶乘除以全部子树大小的乘积，最后用一次模逆元求值。

## 为什么成立

固定子树根最先构筑后，各孩子的合法顺序可以任意交错。多项式系数为其余节点总数的阶乘除以各孩子大小的阶乘。逐层展开抵消这些阶乘，只留下 n 的阶乘与每棵子树大小各一个因子。

## Python 3 实现

```python
class Solution:
    def waysToBuildRooms(self, prevRoom):
        n = len(prevRoom)
        children = [[] for _ in range(n)]
        for i in range(1, n):
            children[prevRoom[i]].append(i)
        order = [0]
        for i in order:
            order.extend(children[i])
        size = [1] * n
        mod = 1000000007
        denom = factorial = 1
        for i in reversed(order):
            factorial = factorial * (i + 1) % mod
            denom = denom * size[i] % mod
            if i:
                size[prevRoom[i]] += size[i]
        return factorial * pow(denom, mod - 2, mod) % mod
```

时间为 O(n+log M)，M 为模数，辅助空间为 O(n)。

## 边界与验证

零号房间已完成，与要求它排在首位等价。父节点编号不一定更小，必须按真实树序累计。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
