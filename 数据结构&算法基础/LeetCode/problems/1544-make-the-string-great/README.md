# 1544. 整理字符串

[力扣中国站原题](https://leetcode.cn/problems/make-the-string-great/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

不断删除相邻且只有大小写不同的同一英文字母，输出稳定结果。

## 用栈消除相邻的同字母异大小写对

让栈保存已处理前缀的稳定结果，新字符若与栈顶 ASCII 编码只差大小写位，就弹出栈顶，否则入栈。

## 为什么成立

旧前缀内部已经没有可删对，加入新字符后唯一可能出现的冲突就在末尾。删除该对后剩下的是旧稳定前缀的一部分，仍然稳定。

## Python 3 实现

```python
class Solution:
    def makeGood(self, s):
        stack = []
        for c in s:
            if stack and ord(stack[-1]) ^ ord(c) == 32:
                stack.pop()
            else:
                stack.append(c)
        return "".join(stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

输入限定为英文字母，才能用异或三十二判断。全部抵消时输出空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
