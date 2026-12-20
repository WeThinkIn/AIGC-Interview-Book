# 3575. 最大好子树分数

[力扣中国站原题](https://leetcode.cn/problems/maximum-good-subtree-score/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3501-3600.md)

每棵子树内选择一批节点，所有选中数字的十进制数位都不能重复，求各子树最大总和的和。

## 按十进制数字集合合并各棵子树的最优得分

后序遍历每个节点，用十位掩码记录已经使用过的数字，对每种掩码只保留最大和。初始允许不选节点。合并孩子时，只组合位集合互不相交的两种方案。

## 为什么成立

不同子树的选择能否合并只由使用过的数字决定。同一掩码下较高得分总不会更差，合并全部孩子后取最大值就得到该子树的答案。

## Python 3 实现

```python
class Solution:
    def goodSubtreeSum(self, vals, par):
        children = [[] for _ in vals]
        for v in range(1, len(vals)):
            children[par[v]].append(v)
        order = [0]
        for i in order:
            order.extend(children[i])
        tables = [None] * len(vals)
        result = 0
        for u in reversed(order):
            best = {0: 0}
            mask = 0
            for c in str(vals[u]):
                bit = 1 << int(c)
                if mask & bit:
                    break
                mask |= bit
            else:
                best[mask] = vals[u]
            for v in children[u]:
                other = tables[v]
                tables[v] = None
                if len(other) > len(best):
                    best, other = other, best
                after = best.copy()
                for a, x in other.items():
                    if not a:
                        continue
                    for b, y in best.items():
                        if not a & b and x + y > after.get(a | b, -1):
                            after[a | b] = x + y
                best = after
            tables[u] = best
            result += max(best.values())
        return result % 1_000_000_007
```

时间为 O(n·4¹⁰) 宽松上界，辅助空间为 O(n·2¹⁰) 上界。

## 边界与验证

单个节点自己的数位也可能重复，这种节点只能跳过。先按原数值比较分数，最后再对总和取模。

本地通过 4 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 树 · 深度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
