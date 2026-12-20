# 947. 移除最多的同行或同列石头

[力扣中国站原题](https://leetcode.cn/problems/most-stones-removed-with-same-row-or-column/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次只能移走与其他石头同行或同列的一块石头，求最多能移走多少块。

## 将石头视作行列二分图中的边

给行和列设置互不相交的编号，逐块石头合并所在行列，统计出现过的编号形成的连通分量数。

## 为什么成立

共行或共列关系把石头划分为互不影响的分量，每个分量最后一块无法移走。把分量内的石头按相邻关系构成生成树，从叶到根移除即可只留一块。

## Python 3 实现

```python
class Solution:
    def removeStones(self, stones):
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for x, y in stones:
            a, b = find(x), find(~y)
            if a != b:
                parent[a] = b
        return len(stones) - len({find(x) for x in parent})
```

时间为 O(n log n)，路径折半且未按秩合并，辅助空间为 O(n)。

## 边界与验证

零号行和零号列不能混用，列取按位取反后的负数编号。孤立石头单独形成一个分量。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 并查集 · 图 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
