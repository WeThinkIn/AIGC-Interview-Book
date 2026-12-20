# 1600. 王位继承顺序

[力扣中国站原题](https://leetcode.cn/problems/throne-inheritance/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

维护家族中的出生和死亡事件，每次查询返回仍然在世者的继承顺序。

## 按出生先后做家族树的前序遍历

为每个人维护按出生次序排列的孩子列表。死亡只登记名字。查询时使用显式栈做前序遍历，跳过已经去世的人，但仍展开其子女。

## 为什么成立

继承规则先轮到本人，再按出生顺序处理各个孩子的完整后代，正好是有序树的前序遍历。死亡只改变该节点是否进入结果。

## Python 3 实现

```python
class ThroneInheritance:
    def __init__(self, kingName):
        self.king = kingName
        self.children = {kingName: []}
        self.dead = set()

    def birth(self, parentName, childName):
        self.children[parentName].append(childName)
        self.children[childName] = []

    def death(self, name):
        self.dead.add(name)

    def getInheritanceOrder(self):
        order = []
        stack = [self.king]
        while stack:
            name = stack.pop()
            if name not in self.dead:
                order.append(name)
            stack.extend(reversed(self.children[name]))
        return order
```

时间为 出生与死亡期望 O(1)，查询 O(n)，辅助空间为 O(n)。

## 边界与验证

不能在死亡时删除整棵子树。使用栈时按逆序压入孩子，才能让较早出生的孩子先被访问。

本地通过 1 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 设计 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
