# 1472. 设计浏览器历史记录

[力扣中国站原题](https://leetcode.cn/problems/design-browser-history/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

实现访问网页、回退和前进，新访问会清除当前页之后的可用记录。

## 用当前位置与可前进上界管理历史

以两个下标分别表示当前页和有效历史末端。访问新网址时写入下一格，将有效末端也移到那里。

## 为什么成立

有效记录始终是数组开头到末端这一段。末端之外的旧值不能被前进操作读到，因此等价于访问时删除原来的后续历史。

## Python 3 实现

```python
class BrowserHistory:
    def __init__(self, homepage):
        self.pages = [homepage]
        self.pos = self.end = 0

    def visit(self, url):
        self.pos += 1
        if self.pos == len(self.pages):
            self.pages.append(url)
        else:
            self.pages[self.pos] = url
        self.end = self.pos

    def back(self, steps):
        self.pos = max(0, self.pos - steps)
        return self.pages[self.pos]

    def forward(self, steps):
        self.pos = min(self.end, self.pos + steps)
        return self.pages[self.pos]
```

时间为 访问均摊 O(1)，前进后退 O(1)，辅助空间为 O(v)，v 为访问次数。

## 边界与验证

移动步数过大时停在首页或有效末页。后退后访问新地址不允许再次前进到旧分支。

本地通过 1 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 数组 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
