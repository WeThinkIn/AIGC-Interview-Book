# 1993. 树上的操作

[力扣中国站原题](https://leetcode.cn/problems/operations-on-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

实现树节点的按用户加锁、解锁和升级，升级需目标及祖先未锁且至少一个后代已锁。

## 用父链核验升级条件，再用子树遍历释放已有锁

为每点保存锁的持有者，零表示空闲。升级先检查当前点和所有祖先，检查通过后扫描后代，发现锁就清除，并在确有锁时为当前点加锁。

## 为什么成立

祖先检查失败时没有改动。检查通过后，只要发现第一把后代锁，升级就一定合法，可直接清除全部后代锁。若没有任何后代锁，扫描过程不会写入，仍保持原状态。

## Python 3 实现

```python
class LockingTree:
    def __init__(self, parent):
        self.parent = parent
        self.owner = [0] * len(parent)
        self.children = [[] for _ in parent]
        for i in range(1, len(parent)):
            self.children[parent[i]].append(i)

    def lock(self, num, user):
        if self.owner[num]:
            return False
        self.owner[num] = user
        return True

    def unlock(self, num, user):
        if self.owner[num] != user:
            return False
        self.owner[num] = 0
        return True

    def upgrade(self, num, user):
        p = num
        while p >= 0:
            if self.owner[p]:
                return False
            p = self.parent[p]
        stack = self.children[num].copy()
        found = False
        while stack:
            x = stack.pop()
            if self.owner[x]:
                self.owner[x] = 0
                found = True
            stack.extend(self.children[x])
        if found:
            self.owner[num] = user
        return found
```

时间为 初始化 O(n)，加锁和解锁 O(1)，升级最坏 O(n)，辅助空间为 O(n)。

## 边界与验证

普通加锁只看节点自身。升级会清除其他用户的后代锁，普通解锁则必须匹配持有者。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 设计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
