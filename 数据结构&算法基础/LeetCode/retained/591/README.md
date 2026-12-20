# 591. 标签验证器

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/591/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 直接跳到下一个尖括号，并先校验根的闭合位置

合法输入只能包含一个根标签。每次只检查下一个左尖括号开始的标记，名称须为 1 至 9 个 ASCII 大写字母。CDATA 只允许在标签内出现并整体跳过。外层栈首次清空时必须刚好读到末尾，才能排除连续两个根标签。时间 O(n)，辅助空间 O(h)，h 为嵌套深度。

该 Python 3 版本已通过 3 组公开样例和 98 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def isValid(self, code):
        if not code.startswith("<") or not code.endswith(">"):
            return False
        i = 0
        stack = []
        while i >= 0:
            if code.startswith("<![CDATA[", i):
                if not stack:
                    return False
                end = code.find("]]>", i + 9)
                if end < 0:
                    return False
                i = code.find("<", end + 3)
                continue
            close = code.startswith("</", i)
            left = i + 1 + close
            right = code.find(">", left, left + 10)
            if right <= left:
                return False
            name = code[left:right]
            if not (name.isascii() and name.isalpha() and name.isupper()):
                return False
            if close:
                if not stack or stack.pop() != name:
                    return False
                if not stack:
                    return right + 1 == len(code)
            else:
                stack.append(name)
            i = code.find("<", right + 1)
        return False
```
