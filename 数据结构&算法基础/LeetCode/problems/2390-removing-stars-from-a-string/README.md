# 2390. 从字符串中移除星号

[力扣中国站原题](https://leetcode.cn/problems/removing-stars-from-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每个星号都要和它左边最近的普通字符一起删除，求最终剩余字符串。

## 用栈删除最近一个未被移除的字符

从左到右扫描，普通字符压栈，星号直接弹出栈顶，最后把栈中的字符按原顺序拼接。

## 为什么成立

每次处理星号时，栈中恰好存放此前没有被删除的普通字符，栈顶就是距离该星号最近的一位。弹出后这一性质继续保持。

## Python 3 实现

```python
class Solution:
    def removeStars(self, s):
        stack = []
        for x in s:
            if x == "*":
                stack.pop()
            else:
                stack.append(x)
        return "".join(stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

题目保证所有删除操作都合法。连续星号会向左逐个删除，栈可以最终为空。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
