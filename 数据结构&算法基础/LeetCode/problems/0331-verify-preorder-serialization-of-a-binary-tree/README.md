# 331. 验证二叉树的前序序列化

[力扣中国站原题](https://leetcode.cn/problems/verify-preorder-serialization-of-a-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/verify-preorder-serialization-of-a-binary-tree/submissions/764044870/)已核对 152/152 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 82.94%。 [查看同语言对比](../../官方判题.md)

判断逗号分隔的先序序列能否表示一棵完整二叉树，空节点以井号表示。

## 统计还需填入的子节点位置

开始时有一个根位置。每个标记占用一个位置，非空节点再提供两个孩子位置，空节点不提供新位置。

## 为什么成立

从先序顺序依次填入最靠前的空位时，只要还有位置就能继续。中途无位置或结束时仍有位置都说明无法恰好构成一棵树。

## Python 3 实现

```python
class Solution:
    def isValidSerialization(self, preorder):
        slots = 1
        for value in preorder.split(","):
            if slots == 0:
                return False
            slots += -1 if value == "#" else 1
        return slots == 0
```

时间为 O(n)，n 为字符串长度，辅助空间为 O(n)，用于分词。

## 边界与验证

单个井号代表合法空树。实际节点没有孩子时仍需两个空标记。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 字符串 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
