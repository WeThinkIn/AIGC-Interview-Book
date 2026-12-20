# LCP 46. 志愿者调配

[力扣中国站原题](https://leetcode.cn/problems/05ZEDJ/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

零号场馆的最终人数遗失，已知总初始人数、其他场馆的最终人数和每天的调配方式，恢复初始分布。

## 把缺失人数当成未知量，逆序恢复每一天

设零号场馆最终有 x 人。每个场馆用系数对表示人数 aᵢx+bᵢ。逆向遍历计划，将减半还原为翻倍，将邻居加人还原为减人，将邻居减人还原为加人。最后代入初始总数解出 x。

## 为什么成立

每种操作及其逆操作都保持一次表达式的形式。逆推结束后，各表达式恰好描述了初始人数，利用总人数方程在答案唯一时就能确定全部系数对应的实际人数。dᵢ 为第 i 次邻接调整影响的邻居数。

## Python 3 实现

```python
class Solution:
    def volunteerDeployment(self, finalCnt, totalNum, edges, plans):
        n = len(finalCnt) + 1
        graph = [[] for _ in range(n)]
        for i, j in edges:
            graph[i].append(j)
            graph[j].append(i)
        a = [1] + [0] * (n - 1)
        b = [0] + finalCnt
        for op, i in reversed(plans):
            if op == 1:
                a[i] *= 2
                b[i] *= 2
            else:
                sign = -1 if op == 2 else 1
                u, v = sign * a[i], sign * b[i]
                for j in graph[i]:
                    a[j] += u
                    b[j] += v
        x = (totalNum - sum(b)) // sum(a)
        return [k * x + v for k, v in zip(a, b)]
```

时间为 O(n+m+Σdᵢ)，辅助空间为 O(n+m)。

## 边界与验证

已知的是初始总人数，调配过程不保证总数不变。使用整数计算，依赖给定输入可以唯一还原。

本地通过 1 组公开输入和 114 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
