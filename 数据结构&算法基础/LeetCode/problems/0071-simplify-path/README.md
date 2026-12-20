# 71. 简化路径

[力扣中国站原题](https://leetcode.cn/problems/simplify-path/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/simplify-path/submissions/764035382/)已核对 265/265 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 41.99%。 [查看同语言对比](../../官方判题.md)

将绝对路径化为仅保留有效目录名和单个分隔符的规范路径。

## 用目录栈消去当前目录与父目录

按斜杠切分，跳过空项和单点。遇到双点时弹出最近的目录，普通名字则入栈。最后用单个斜杠连接各项。

## 为什么成立

扫描完每个片段后，栈就是从根目录到当前目录的有效路径。父目录操作只影响栈顶，空栈时停留在根目录。

## Python 3 实现

```python
class Solution:
    def simplifyPath(self, path: str) -> str:
        stack = []
        for part in path.split("/"):
            if not part or part == ".":
                continue
            if part == "..":
                if stack:
                    stack.pop()
            else:
                stack.append(part)
        return "/" + "/".join(stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

三个点或包含点的目录名都属于普通名称。输出为空时仍应保留根目录斜杠。

本地通过 5 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
