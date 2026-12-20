# 297. 二叉树的序列化与反序列化

[力扣中国站原题](https://leetcode.cn/problems/serialize-and-deserialize-binary-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/serialize-and-deserialize-binary-tree/submissions/764040450/)已核对 53/53 个用例。运行时间 92 ms，击败 **78.21%**，内存 22 MB，击败 86.84%。 [查看同语言对比](../../官方判题.md)

设计二叉树的编码与解码操作，要求往返后保留全部节点值和树形。

## 层序编码保留中间空位，省略尾部空位

按层序写出节点值和代表空指针的井号。末尾连续空指针可以省略。解码时对队列中的每个非空节点依次读取左右孩子，数据耗尽就补空指针。

## 为什么成立

每个非空节点在编码和解码时都占用相同的两个孩子位置，队列中的节点次序也一致。由根向下可以唯一恢复整棵树。

## Python 3 实现

```python
from collections import deque


class Codec:
    def serialize(self, root):
        values = []
        queue = deque([root])
        while queue:
            node = queue.popleft()
            if node is None:
                values.append("#")
            else:
                values.append(str(node.val))
                queue.extend((node.left, node.right))
        while values and values[-1] == "#":
            values.pop()
        return ",".join(values)

    def deserialize(self, data):
        if not data:
            return None
        values = iter(data.split(","))
        root = TreeNode(int(next(values)))
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for side in ("left", "right"):
                value = next(values, "#")
                if value != "#":
                    child = TreeNode(int(value))
                    setattr(node, side, child)
                    queue.append(child)
        return root
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

只有尾部空标记可删除。删除中间的空位会混淆左孩子和右孩子。空树编码为空串。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 设计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
