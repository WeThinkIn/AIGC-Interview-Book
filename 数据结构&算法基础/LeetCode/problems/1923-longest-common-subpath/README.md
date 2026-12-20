# 1923. 最长公共子路径

[力扣中国站原题](https://leetcode.cn/problems/longest-common-subpath/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给出多条城市路径，求在每条路径中都连续出现的最长城市序列长度。

## 在最短路径上建后缀自动机，汇总各路径的匹配长度

为最短路径构建后缀自动机。逐条扫描其余路径，记录每个状态在当前路径中达到的最长匹配。按状态最大长度降序将匹配沿后缀链接传给更短状态，再和此前的公共长度取最小值。

## 为什么成立

同一状态中的子串都是对应最长串的后缀，匹配一个长串也就匹配了它的各个后缀。沿链接传播时按父状态长度截断便能补齐这些匹配。逐路径取最小值得到各状态共同可达的长度，最大者就是答案。

## Python 3 实现

```python
class Solution:
    def longestCommonSubpath(self, n, paths):
        base = min(paths, key=len)
        go = [{}]
        link = [-1]
        length = [0]
        last = 0
        for x in base:
            cur = len(go)
            go.append({})
            length.append(length[last] + 1)
            link.append(0)
            p = last
            while p >= 0 and x not in go[p]:
                go[p][x] = cur
                p = link[p]
            if p >= 0:
                q = go[p][x]
                if length[p] + 1 == length[q]:
                    link[cur] = q
                else:
                    clone = len(go)
                    go.append(go[q].copy())
                    length.append(length[p] + 1)
                    link.append(link[q])
                    while p >= 0 and go[p].get(x) == q:
                        go[p][x] = clone
                        p = link[p]
                    link[cur] = link[q] = clone
            last = cur
        order = sorted(range(1, len(go)), key=length.__getitem__, reverse=True)
        best = length.copy()
        for path in paths:
            if path is base:
                continue
            match = [0] * len(go)
            v = h = 0
            for x in path:
                while v and x not in go[v]:
                    v = link[v]
                    h = length[v]
                if x in go[v]:
                    v = go[v][x]
                    h += 1
                    if h > match[v]:
                        match[v] = h
                else:
                    h = 0
            for v in order:
                p = link[v]
                z = min(match[v], length[p])
                if z > match[p]:
                    match[p] = z
                best[v] = min(best[v], match[v])
        return max(best)
```

时间为 O(L+s log s) 期望，L 为总长度，s 为最短路径长度，辅助空间为 O(s)。

## 边界与验证

不使用滚动哈希，城市编号直接作为转移键。自动机以最短路径为基准，每条路径扫描全部状态的总开销仍为线性级别。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 后缀数组 · Suffix Tree

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
