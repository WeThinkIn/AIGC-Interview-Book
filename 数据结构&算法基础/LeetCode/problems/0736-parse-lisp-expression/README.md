# 736. Lisp 语法解析

[力扣中国站原题](https://leetcode.cn/problems/parse-lisp-expression/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/parse-lisp-expression/submissions/764155905/)已核对 66/66 个用例。运行时间 3 ms，击败 **60.00%**，内存 19.7 MB，击败 6.67%。 [查看同语言对比](../../官方判题.md)

求包含整数、变量、加法、乘法及局部绑定的表达式值。

## 递归下降解析并按变量保存绑定栈

分词后递归读取一个完整表达式。每个变量有自己的值栈，进入 let 后依次计算赋值并压栈，读完最后的表达式后按相反顺序恢复。

## 为什么成立

变量引用取栈顶，对应最近的可见绑定。新值在旧环境下求出后才压栈，既符合顺序赋值，又允许同一变量多次重定义，退出作用域后不影响外层。

## Python 3 实现

```python
import re
from collections import defaultdict


class Solution:
    def evaluate(self, expression):
        tokens = re.findall(r"[()]|[^ ()]+", expression)
        env = defaultdict(list)
        i = 0

        def read():
            nonlocal i
            token = tokens[i]
            i += 1
            if token != "(":
                return env[token][-1] if token[0].isalpha() else int(token)
            op = tokens[i]
            i += 1
            if op == "let":
                frame = []
                while tokens[i][0].isalpha() and tokens[i + 1] != ")":
                    name = tokens[i]
                    i += 1
                    value = read()
                    env[name].append(value)
                    frame.append(name)
                result = read()
                for name in reversed(frame):
                    env[name].pop()
            else:
                a = read()
                b = read()
                result = a + b if op == "add" else a * b
            i += 1
            return result

        return read()
```

时间为 O(L) 期望，L 为文本长度，辅助空间为 O(L)。

## 边界与验证

let 最后可能直接返回变量。变量后面紧跟右括号时，应将它当作最终表达式。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 递归 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
