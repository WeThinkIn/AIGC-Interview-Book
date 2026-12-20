# 993. 二叉树的堂兄弟节点

[力扣中国站原题](https://leetcode.cn/problems/cousins-in-binary-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断二叉树中两个不同值对应的节点是否深度相同且父节点不同。

## 逐层比较目标节点的父亲

逐层遍历父节点，检查其孩子是否命中两个目标。第一次命中任一目标的那一层结束时就能做出判断。

## 为什么成立

只有同一轮同时找到两个目标才表示深度一致，再比较父对象是否相同即可排除亲兄弟。

## Python 3 实现

```python
class Solution:
    def isCousins(self, root, x, y):
        q = [root]
        while q:
            a = b = None
            nxt = []
            for p in q:
                for child in (p.left, p.right):
                    if child:
                        if child.val == x:
                            a = p
                        if child.val == y:
                            b = p
                        nxt.append(child)
            if a or b:
                return a is not None and b is not None and a is not b
            q = nxt
        return False
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

w 是最大层宽。若目标之一就是根，它不会与其他节点位于同一层。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
