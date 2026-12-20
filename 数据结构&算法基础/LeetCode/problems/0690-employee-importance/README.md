# 690. 员工的重要性

[力扣中国站原题](https://leetcode.cn/problems/employee-importance/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/employee-importance/submissions/764153463/)已核对 102/102 个用例。运行时间 148 ms，击败 **14.89%**，内存 20.3 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

计算某员工与其全部直接、间接下属的重要度总和。

## 按员工编号建表后遍历下属关系

先将员工编号映射到员工对象，以目标编号初始化栈。每弹出一位员工就累加重要度，并把直接下属的编号加入待访问栈。

## 为什么成立

组织关系满足每人至多有一个直接上级的树形约束。每个后代只有唯一的向下路径，因此都会被处理一次。

## Python 3 实现

```python
class Solution:
    def getImportance(self, employees, id):
        staff = {e.id: e for e in employees}
        stack = [id]
        total = 0
        while stack:
            person = staff[stack.pop()]
            total += person.importance
            stack.extend(person.subordinates)
        return total
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

员工编号未必是连续的数组下标。要保留负的重要度，也要把目标本人计算在内。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
