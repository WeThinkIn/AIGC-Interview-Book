# 591. 标签验证器

[力扣中国站原题](https://leetcode.cn/problems/tag-validator/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/tag-validator/submissions/764161918/)已核对 261/261 个用例。运行时间 1 ms，击败 **30.00%**，内存 19.1 MB，击败 56.67%。 [查看同语言对比](../../官方判题.md)

判断代码是否由唯一的合法根标签包围，并满足标签嵌套和 CDATA 规则。

## 显式标签栈与 CDATA 整段跳过

扫描每个小于号，优先识别 CDATA 并跳至第一个结束标记，否则解析长度一到九的全大写起止标签。栈记录还未闭合的标签。

## 为什么成立

普通内容只能出现在标签内，闭标签必须匹配栈顶。根标签一旦闭合就不能再有任何字符，扫描到末尾时栈空才能保证所有开始标签已经配对。

## Python 3 实现

```python
class Solution:
    def isValid(self, code):
        stack = []
        i = 0
        while i < len(code):
            if i and not stack:
                return False
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = end + 3
            elif code[i] == "<":
                closing = code.startswith("</", i)
                start = i + 1 + closing
                end = code.find(">", start, start + 10)
                if end <= start:
                    return False
                name = code[start:end]
                if not all("A" <= c <= "Z" for c in name):
                    return False
                if closing:
                    if not stack or stack.pop() != name:
                        return False
                else:
                    stack.append(name)
                i = end + 1
            elif not stack:
                return False
            else:
                i += 1
        return i > 0 and not stack
```

时间为 O(n)，辅助空间为 O(n)。

## 对照实现 · 批量越过普通文本，只在标签边界解析

用限定长度的正则检查开始或结束标签，进入标签内部后直接查找下一处小于号。CDATA 块则一直跳到第一个合法结束符。

标签外不能出现独立文本，栈空后必须恰好读完整串。标签内普通文本没有小于号，可整段跳过。闭合时核对栈顶保证嵌套顺序唯一。

时间为 O(n)，辅助空间为 O(h)，h 为嵌套深度。根标签前后都不能附加内容。未闭合的 CDATA、超过九位的标签名和小写字母都会失败。

```python
import re


class Solution:
    def isValid(self, code):
        if not code.startswith("<") or not code.endswith(">"):
            return False
        stack = []
        i = 0
        tag = re.compile(r"<(/?)([A-Z]{1,9})>")
        while i < len(code):
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = end + 3
            else:
                m = tag.match(code, i)
                if m is None:
                    return False
                close, name = m.groups()
                if close:
                    if not stack or stack.pop() != name:
                        return False
                else:
                    stack.append(name)
                i = m.end()
            if not stack:
                return i == len(code)
            i = code.find("<", i)
            if i < 0:
                return False
        return False
```

## 边界与验证

CDATA 不能在根外出现，其内部的尖括号不参与标签配对。普通文本中的孤立小于号必须判为无效。

本地通过 3 组公开输入和 98 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
