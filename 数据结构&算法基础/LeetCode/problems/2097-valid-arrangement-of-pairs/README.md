# 2097. 合法重新排列数对

[力扣中国站原题](https://leetcode.cn/problems/valid-arrangement-of-pairs/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

重排有向数对，使前一对的末项等于后一对的首项，每对恰用一次。

## 用 Hierholzer 算法按退栈顺序拼接欧拉路径

将数对看作有向边，选出度比入度大一的点作为起点。沿未用出边前进，遇到无路可走的点就退栈记入逆向路径，最后倒序还原边。

## 为什么成立

题目保证存在欧拉路径，因此开放路径的起点由度数差决定，回路则任一有出边的点都行。走到尽头再回退记录会把后发现的闭环插入已有路线，所有边恰好弹出一次。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def validArrangement(self, pairs):
        out = defaultdict(list)
        gap = defaultdict(int)
        for x, y in pairs:
            out[x].append(y)
            gap[x] += 1
            gap[y] -= 1
        start = next((x for x, d in gap.items() if d == 1), pairs[0][0])
        stack = [start]
        route = []
        while stack:
            x = stack[-1]
            if out[x]:
                stack.append(out[x].pop())
            else:
                route.append(stack.pop())
        return [[route[i], route[i - 1]] for i in range(len(route) - 1, 0, -1)]
```

时间为 O(m) 期望，辅助空间为 O(m)。

## 边界与验证

所有点度数都平衡时从第一条边的起点出发。使用栈避免深路径递归。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 图 · 数组 · 欧拉路径

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
