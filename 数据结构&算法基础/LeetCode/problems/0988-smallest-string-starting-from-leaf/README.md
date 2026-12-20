# 988. 从叶结点开始的最小字符串

[力扣中国站原题](https://leetcode.cn/problems/smallest-string-starting-from-leaf/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

节点值映射为小写字母，返回从某个叶子读到根形成的最小字典序字符串。

## 维护根路径并仅在叶子处倒序比较

深度优先访问节点，用深度截断上条路径多余的后缀。仅在到达叶子时把路径倒序拼起来与当前答案比较。

## 为什么成立

每个叶子对应唯一一条候选路径。深度优先遍历保留共同的祖先前缀，倒序后就是该叶到根的完整字符串。

## Python 3 实现

```python
class Solution:
    def smallestFromLeaf(self, root):
        best = None
        path = []
        stack = [(root, 0)]
        while stack:
            p, h = stack.pop()
            del path[h:]
            path.append(chr(97 + p.val))
            if not p.left and not p.right:
                s = "".join(reversed(path))
                if best is None or s < best:
                    best = s
            if p.left:
                stack.append((p.left, h + 1))
            if p.right:
                stack.append((p.right, h + 1))
        return best
```

时间为 O(n+L)，L 为所有根叶路径长度之和，辅助空间为 O(h)。

## 边界与验证

一个候选可能是另一个的前缀，按完整字符串比较。深树用显式栈避免递归溢出。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
