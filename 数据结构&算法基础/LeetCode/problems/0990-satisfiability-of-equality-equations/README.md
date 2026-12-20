# 990. 等式方程的可满足性

[力扣中国站原题](https://leetcode.cn/problems/satisfiability-of-equality-equations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断能否对所有字母变量赋整数值，使给出的等式和不等式同时成立。

## 先合并等式再核对不等式

先用并查集合并必须相等的变量，再检查每个不等式的两端是否已经属于同一集合。

## 为什么成立

同一分量通过等式的传递性必须同值。若没有不等式落在同一分量，给不同分量分配不同整数即可满足全部条件。

## Python 3 实现

```python
class Solution:
    def equationsPossible(self, equations):
        parent = {c: c for c in "abcdefghijklmnopqrstuvwxyz"}

        def root(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, op, _, b in equations:
            if op == "=":
                parent[root(a)] = root(b)
        return all(op == "=" or root(a) != root(b) for a, op, _, b in equations)
```

时间为 固定字母表下 O(n)，辅助空间为 O(1)。

## 边界与验证

不等式可能早于相关等式出现，因此不能只在第一次读到时检查。变量与自身不等必然无解。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

并查集 · 图 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
