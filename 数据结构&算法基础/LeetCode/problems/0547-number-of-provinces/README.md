# 547. 省份数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-provinces/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/number-of-provinces/submissions/764054534/)已核对 114/114 个用例。运行时间 4 ms，击败 **76.73%**，内存 20.1 MB，击败 71.08%。 [查看同语言对比](../../官方判题.md)

根据城市直接连接矩阵求省份个数。

## 从未访问城市出发标记整个连通分量

遍历每个城市，遇到未访问城市便启动深度优先遍历，根据矩阵对应行找出所有相邻城市。

## 为什么成立

一次遍历恰好得到与该起点直接或间接相连的全部城市。每次新启动遍历就对应一个尚未统计的省份。

## Python 3 实现

```python
class Solution:
    def findCircleNum(self, isConnected):
        visited = bytearray(len(isConnected))
        total = 0
        for i in range(len(visited)):
            if visited[i]:
                continue
            total += 1
            visited[i] = 1
            stack = [i]
            while stack:
                u = stack.pop()
                for v, edge in enumerate(isConnected[u]):
                    if edge and not visited[v]:
                        visited[v] = 1
                        stack.append(v)
        return total
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

对角线为一，入栈前完成标记可以避免重复处理自身。矩阵的每一行只访问一次。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
