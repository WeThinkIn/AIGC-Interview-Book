# 796. 旋转字符串

[力扣中国站原题](https://leetcode.cn/problems/rotate-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

判断两个字符串是否可以通过若干次左旋互相得到。

## 在两份原串中匹配完整窗口

先比较长度，再把原串重复两次并检查目标是否为其中的连续片段。

## 为什么成立

原串某个后缀接上相应前缀正是一次旋转结果。双倍串中每个与原串等长的窗口都对应一个这样的切分位置。

## Python 3 实现

```python
class Solution:
    def rotateString(self, s, goal):
        return len(s) == len(goal) and goal in s + s
```

时间为 O(n)，按 CPython 长串匹配，辅助空间为 O(n)。

## 边界与验证

长度不同即使能找到子串也无解，零次旋转同样合法。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
