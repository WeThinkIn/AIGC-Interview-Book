# 2296. 设计一个文本编辑器

[力扣中国站原题](https://leetcode.cn/problems/design-a-text-editor/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

实现插入文本、向左删除、移动光标并返回光标前最多十个字符的文本编辑器。

## 用两个栈保存光标两侧的字符

左栈正序保存光标左边内容，右栈逆序保存右边内容。插入和删除直接修改左栈尾部，移动光标就把一个栈顶的字符逐个移到另一个栈顶。

## 为什么成立

两个栈顶分别是最接近光标的左右字符。移动一步只改变一个字符所属的栈，不改变全文顺序。左栈的末十个字符始终就是需要返回的预览。

## Python 3 实现

```python
class TextEditor:
    def __init__(self):
        self.left = []
        self.right = []

    def addText(self, text):
        self.left.extend(text)

    def deleteText(self, k):
        size = min(k, len(self.left))
        if size:
            del self.left[-size:]
        return size

    def cursorLeft(self, k):
        for _ in range(min(k, len(self.left))):
            self.right.append(self.left.pop())
        return "".join(self.left[-10:])

    def cursorRight(self, k):
        for _ in range(min(k, len(self.right))):
            self.left.append(self.right.pop())
        return "".join(self.left[-10:])
```

时间为 每次操作均摊 O(k + 1)，k 为增删或移动的字符数，辅助空间为 O(n)，n 为文本长度。

## 边界与验证

移动和删除都要截断到可用长度，删除零个字符时避免用负零切片误删全文。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 链表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
