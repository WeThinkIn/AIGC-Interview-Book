# 797. 所有可能的路径

[力扣中国站原题](https://leetcode.cn/problems/all-paths-from-source-to-target/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

列出从节点零到最后一个节点的所有有向路径。

## 用回溯枚举有向无环图的全部源汇路径

用同一列表保存当前路径。沿边深入时压入下个点，遇到终点则复制列表，返回时弹出刚加入的点。

## 为什么成立

有向无环图上沿边前进不会遇到当前路径中已有的点，依次枚举每个后继即可覆盖全部合法路径。

## Python 3 实现

```python
class Solution:
    def allPathsSourceTarget(self, graph):
        target = len(graph) - 1
        path = [0]
        paths = []

        def dfs(u):
            if u == target:
                paths.append(path[:])
                return
            for v in graph[u]:
                path.append(v)
                dfs(v)
                path.pop()

        dfs(0)
        return paths
```

时间为 O(n·2ⁿ) 上界，辅助空间为 O(n) 不含结果。

## 边界与验证

不同路径可能共享中间点，不能跨路径使用全局已访问集合。保存结果时要复制当前路径。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
