# 1948. 删除系统中的重复文件夹

[力扣中国站原题](https://leetcode.cn/problems/delete-duplicate-folders-in-system/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

若两个文件夹的非空子目录集合及其递归结构完全相同，删除所有这样的文件夹与后代，返回剩余完整路径。

## 对子目录名称和形状联合编号，一次性跳过所有重复子树

先把路径建成树，子节点总比父节点更晚创建。倒序处理节点，对按名称排序的孩子名称与子树编号序列分配唯一编号。统计完成后，从根出发跳过重复编号的整棵子树。

## 为什么成立

相同的子目录结构当且仅当排序后的名称、子结构编号逐项一致。全部编号在原树上计算一次，因此删除后新出现的相同结构不会继续被删。L 为输入路径段总数，N 是目录数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def deleteDuplicateFolder(self, paths):
        children = [{}]
        for path in paths:
            u = 0
            for name in path:
                if name not in children[u]:
                    children[u][name] = len(children)
                    children.append({})
                u = children[u][name]
        labels = [0] * len(children)
        intern = {}
        freq = Counter()
        for u in range(len(children) - 1, 0, -1):
            if not children[u]:
                continue
            key = tuple(sorted((name, labels[v]) for name, v in children[u].items()))
            code = intern.setdefault(key, len(intern) + 1)
            labels[u] = code
            freq[code] += 1
        out = []
        stack = [(0, [])]
        while stack:
            u, path = stack.pop()
            for name, v in children[u].items():
                if freq[labels[v]] <= 1:
                    row = path + [name]
                    out.append(row)
                    stack.append((v, row))
        return out
```

时间为 期望 O(L+N log N)，辅助空间为 O(N) 不计输出路径。

## 边界与验证

空叶节点用零编号且不参与重复统计。当前文件夹自己的名称不应纳入比较，父目录比较孩子时才需要名称。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 字典树 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
