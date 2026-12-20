# 721. 账户合并

[力扣中国站原题](https://leetcode.cn/problems/accounts-merge/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/accounts-merge/submissions/764155094/)已核对 53/53 个用例。运行时间 24 ms，击败 **73.19%**，内存 22 MB，击败 71.92%。 [查看同语言对比](../../官方判题.md)

若两个账号共享邮箱，它们属于同一人。合并所有直接或间接关联的账号，组内邮箱有序且不重复。

## 按共同邮箱合并账号，再按分组收集唯一邮箱

对每个邮箱只保留第一次出现的账号。后续遇到同一邮箱就用并查集合并两个账号。遍历邮箱表，根据最终根节点分组并排序。

## 为什么成立

相同邮箱的账号全部连接到首次出现的账号，连通性与两两连接一致。并查集维护这种关系的传递闭包。E 为邮箱出现总数，U 为不同邮箱数，邮箱长度按题目上界计。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def accountsMerge(self, accounts):
        parent = list(range(len(accounts)))
        size = [1] * len(parent)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owners = {}
        for i, items in enumerate(accounts):
            for email in items[1:]:
                if email not in owners:
                    owners[email] = i
                    continue
                x, y = find(i), find(owners[email])
                if x != y:
                    if size[x] < size[y]:
                        x, y = y, x
                    parent[y] = x
                    size[x] += size[y]
        merged = defaultdict(list)
        for email, i in owners.items():
            merged[find(i)].append(email)
        return [[accounts[i][0], *sorted(group)] for i, group in merged.items()]
```

时间为 O(E·α(n)+U log U)，辅助空间为 O(n+U)。

## 边界与验证

同名不能作为合并依据。收集时需要再找一次当前根节点，因为前面保存的账号可能已经被合并。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
