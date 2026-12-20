# LCP 52. 二叉搜索树染色

[力扣中国站原题](https://leetcode.cn/problems/QO5KpG/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

一棵二叉搜索树初始全蓝，反复给某个数值闭区间染色，统计最后的红色节点。

## 倒序处理染色，用并查集跳过已定色节点

中序遍历把节点值映射到有序下标。逆序处理染色操作，每个下标第一次被覆盖时颜色已确定。处理后令它指向右侧下一个未定色位置，用路径压缩跳过已经着色的部分。

## 为什么成立

任一节点只受最后一条包含它的操作影响，倒序首次覆盖正好对应这条操作。处理一个节点就把它永久移出待处理集合，合计只需做 n 次删除和每个区间一次初始查询。

## Python 3 实现

```python
class Solution:
    def getNumber(self, root, ops):
        stack = []
        index = {}
        node = root
        while node or stack:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            index[node.val] = len(index)
            node = node.right
        parent = list(range(len(index) + 1))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        red = 0
        for color, x, y in reversed(ops):
            i, end = find(index[x]), index[y]
            while i <= end:
                red += color
                parent[i] = find(i + 1)
                i = parent[i]
        return red
```

时间为 期望 O((n+q) log(n+1)) 上界，辅助空间为 O(n)。

## 边界与验证

题目保证两个区间端点在树中。数组末尾额外留一个哨兵，保证最后一个节点确定颜色后仍能查找后继。

本地通过 2 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 线段树 · 二叉搜索树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
